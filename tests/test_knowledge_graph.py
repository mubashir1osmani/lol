"""Offline stdlib-only unit tests for the LiteLLM Knowledge Graph builder, refresher, queries, and agent tools."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from aria.core.config import Config, get_config
from aria.core.schedule import UTC
from aria.core.store import Store
from aria.pr_review.kg_builder import (
    KG_SCHEMA_VERSION,
    build_graph_from_dir,
    build_graph_from_tar_stream,
    classify_path,
    is_kg_stale,
    parse_python_source,
    path_to_module_name,
    read_kg_meta,
    refresh_knowledge_graph,
)
from aria.pr_review.kg_query import (
    kg_bundle_overview,
    kg_impact,
    kg_lookup_path,
    kg_status,
    kg_where_should,
)
from aria.pr_review.review_agent import (
    SYSTEM_PROMPT,
    TOOLS,
    ReviewContext,
    _READ_ONLY_DEDUPE_TOOLS,
    _sdk_tools,
    build_system_prompt,
    execute_tool,
    tool_definitions,
    tool_review_bundle,
)
from aria.pr_review.review_github import Snapshot
from aria.pr_review.reviews import DEFAULT_REVIEW_BOTS


def _write_mini_repo(root: Path) -> None:
    files: dict[str, str] = {
        "litellm/__init__.py": (
            '"""LiteLLM root package."""\n'
            "from litellm.main import completion\n"
            "from litellm.utils import get_provider_batches_config\n"
        ),
        "litellm/main.py": (
            "from litellm.litellm_core_utils.litellm_logging import Logging\n"
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "def completion(model: str):\n    return model\n"
        ),
        "litellm/utils.py": (
            "from litellm.litellm_core_utils.litellm_logging import Logging\n"
            "def get_provider_batches_config(provider: str):\n    return None\n"
        ),
        "litellm/router.py": (
            "from litellm.caching.caching import DualCache\n"
            "class Router:\n    pass\n"
        ),
        "litellm/router_strategy/simple_shuffle.py": (
            "from litellm.router import Router\n"
            "class SimpleShuffle:\n    pass\n"
        ),
        "litellm/caching/caching.py": (
            "class BaseCache:\n    pass\n"
            "class DualCache(BaseCache):\n    pass\n"
        ),
        "litellm/litellm_core_utils/litellm_logging.py": (
            '"""Logging helper with sk-secret123456789012345678901234 and @everyone mention."""\n'
            "class Logging:\n    pass\n"
            "def mask_sensitive_values(d):\n    return d\n"
        ),
        "litellm/llms/custom_httpx/http_handler.py": (
            "class HTTPHandler:\n    def post(self, url):\n        return url\n"
        ),
        "litellm/llms/base_llm/batches/transformation.py": (
            "class BaseBatchesConfig:\n    pass\n"
        ),
        "litellm/llms/openai_like/providers.json": json.dumps(
            {"providers": {"deepseek": {}, "fireworks_ai": {}}}
        ),
        "litellm/llms/openai_like/dynamic_config.py": (
            "class OpenAILikeConfig:\n    pass\n"
        ),
        "litellm/llms/anthropic/common_utils.py": (
            "class AnthropicError(Exception):\n    pass\n"
        ),
        "litellm/llms/anthropic/batches/transformation.py": (
            "from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig\n"
            "from ..common_utils import AnthropicError\n"
            "class AnthropicBatchesConfig(BaseBatchesConfig):\n    pass\n"
        ),
        "litellm/llms/anthropic/batches/handler.py": (
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "class AnthropicBatchesHandler:\n    pass\n"
        ),
        "litellm/llms/xai/batches/transformation.py": (
            "from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig\n"
            "class XAIBatchesConfig(BaseBatchesConfig):\n    pass\n"
        ),
        "litellm/batches/main.py": (
            "def client(fn):\n    return fn\n\n"
            "@client\n"
            "async def acreate_batch():\n    return None\n"
        ),
        "litellm/proxy/proxy_server.py": (
            "from litellm.router import Router\n"
            "llm_router = None\n"
            "def health():\n    return 'ok'\n"
        ),
        "litellm/proxy/management_endpoints/key_management.py": (
            "from litellm.proxy.proxy_server import llm_router\n"
            "def generate_key():\n    return None\n"
        ),
        "litellm/proxy/auth/auth_checks.py": (
            "def get_team_object(team_id):\n    return team_id\n"
        ),
        "litellm/integrations/custom_logger.py": (
            "class CustomLogger:\n    pass\n"
        ),
        "litellm/integrations/prometheus.py": (
            "from litellm.integrations.custom_logger import CustomLogger\n"
            "class PrometheusLogger(CustomLogger):\n    pass\n"
        ),
        "litellm/integrations/websearch_interception/handler.py": (
            "from litellm.integrations.custom_logger import CustomLogger\n"
            "from litellm.proxy.proxy_server import llm_router\n"
            "class WebSearchHandler(CustomLogger):\n    pass\n"
        ),
        "litellm/enterprise/litellm_enterprise/audit_logs.py": (
            "class EnterpriseAuditLogger:\n    pass\n"
        ),
        "litellm/broken_syntax.py": "def broken(:\n    pass\n",
        "model_prices_and_context_window.json": json.dumps({"gpt-4o": {"max_tokens": 4096}}),
        "litellm/model_prices_and_context_window_backup.json": json.dumps({"gpt-4o": {"max_tokens": 4096}}),
        "docs/my-website/docs/providers/anthropic.md": "---\ntitle: Anthropic Provider\n---\n# Anthropic\n",
        "tests/unit/litellm_core_utils/test_litellm_logging.py": (
            "from litellm.litellm_core_utils.litellm_logging import mask_sensitive_values\n"
            "def test_mask():\n    assert mask_sensitive_values({}) == {}\n"
        ),
        "tests/unit/llms/anthropic/batches/test_transformation.py": (
            "from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig\n"
            "def test_cfg():\n    assert AnthropicBatchesConfig is not None\n"
        ),
        "tests/unit/integrations/test_prometheus.py": (
            "from litellm.integrations.prometheus import PrometheusLogger\n"
            "def test_prom():\n    assert PrometheusLogger is not None\n"
        ),
    }
    for rel, content in files.items():
        full = root / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")


def _tar_gz_bytes_from_dir(root: Path, prefix: str = "BerriAI-litellm-abc123") -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                tar.add(path, arcname=f"{prefix}/{rel}")
    buf.seek(0)
    return buf


class KnowledgeGraphBuilderTests(unittest.TestCase):
    def test_ast_parsing_extracts_symbols_relative_imports_and_handles_syntax_errors(self) -> None:
        src = (
            '"""Batch transformation config."""\n'
            "from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig\n"
            "from ..common_utils import HelperError\n"
            "class MyConfig(BaseBatchesConfig):\n"
            "    pass\n"
            "@client\n"
            "async def acreate_batch():\n"
            "    return None\n"
        )
        parsed = parse_python_source("litellm/llms/demo/batches/transformation.py", src)
        self.assertEqual(parsed["module_name"], "litellm.llms.demo.batches.transformation")
        self.assertEqual(parsed["docstring"], "Batch transformation config.")
        names = {sym[0]: sym[1] for sym in parsed["symbols"]}
        self.assertEqual(names["MyConfig"], "class")
        self.assertEqual(names["acreate_batch"], "function")
        self.assertIn(("litellm.llms.base_llm.batches.transformation", "BaseBatchesConfig"), parsed["imports"])
        self.assertIn(("litellm.llms.demo.common_utils", "HelperError"), parsed["imports"])
        self.assertTrue(parsed["flags"].get("has_config_class"))
        self.assertTrue(parsed["flags"].get("has_client_decorator"))
        self.assertTrue(parsed["flags"].get("is_transformation"))

        bad = parse_python_source("litellm/bad.py", "def broken(:\n")
        self.assertTrue(bad["flags"].get("syntax_error"))
        self.assertEqual(bad["symbols"], [])

    def test_path_classification_and_module_naming(self) -> None:
        self.assertEqual(path_to_module_name("litellm/llms/anthropic/batches/transformation.py"), "litellm.llms.anthropic.batches.transformation")
        self.assertEqual(path_to_module_name("litellm/enterprise/litellm_enterprise/audit.py"), "litellm_enterprise.audit")
        self.assertEqual(classify_path("litellm/llms/anthropic/batches/transformation.py")["area"], "provider")
        self.assertEqual(classify_path("litellm/llms/openai_like/providers.json")["area"], "provider_openai_like")
        self.assertEqual(classify_path("litellm/proxy/auth/auth_checks.py")["area"], "proxy_auth")
        self.assertEqual(classify_path("litellm/router_strategy/simple_shuffle.py")["area"], "router")
        self.assertEqual(classify_path("litellm/caching/caching.py")["area"], "caching")
        self.assertEqual(classify_path("litellm/integrations/prometheus.py")["area"], "integrations")
        self.assertEqual(classify_path("litellm/enterprise/litellm_enterprise/audit.py")["area"], "enterprise")
        self.assertEqual(classify_path("docs/my-website/docs/providers/anthropic.md")["provider"], "anthropic")
        self.assertIsNone(classify_path("tests/unit/llms/__init__.py")["provider"])

    def test_build_from_dir_and_streaming_tarball_match(self) -> None:
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            _write_mini_repo(repo_dir)
            db_dir = Path(tmp) / "from_dir.db"
            db_tar = Path(tmp) / "from_tar.db"

            stats_dir = build_graph_from_dir(repo_dir, db_dir, commit_sha=sha)
            tar_stream = _tar_gz_bytes_from_dir(repo_dir)
            stats_tar = build_graph_from_tar_stream(tar_stream, db_tar, commit_sha=sha)

            self.assertEqual(stats_dir.commit_sha, sha)
            self.assertEqual(stats_dir.modules, stats_tar.modules)
            self.assertEqual(stats_dir.symbols, stats_tar.symbols)
            self.assertEqual(stats_dir.edges, stats_tar.edges)
            self.assertEqual(stats_dir.providers, stats_tar.providers)
            self.assertEqual(stats_dir.test_mappings, stats_tar.test_mappings)
            self.assertEqual(stats_dir.docs, 1)
            self.assertGreaterEqual(stats_dir.conventions, 10)
            self.assertGreater(stats_dir.db_size_bytes, 0)

            meta = read_kg_meta(db_tar)
            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual(meta["commit_sha"], sha)
            self.assertEqual(meta["schema_version"], KG_SCHEMA_VERSION)
            self.assertFalse(is_kg_stale(db_tar, refresh_hours=24))
            self.assertTrue(
                is_kg_stale(db_tar, refresh_hours=24, now=datetime.now(UTC) + timedelta(hours=25))
            )

    def test_refresh_respects_disabled_flag_freshness_and_background_thread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            _write_mini_repo(repo_dir)
            db_path = Path(tmp) / "kg.db"

            default_cfg = replace(
                Config("tok", "111", "222"),
                kg_db_path=str(db_path),
            )
            self.assertFalse(default_cfg.kg_enabled)
            self.assertFalse(refresh_knowledge_graph(default_cfg, background=False))
            self.assertFalse(db_path.exists())

            disabled_cfg = replace(
                Config("tok", "111", "222"),
                kg_enabled=False,
                kg_db_path=str(db_path),
            )
            self.assertFalse(refresh_knowledge_graph(disabled_cfg, background=False))
            self.assertFalse(db_path.exists())

            enabled_cfg = replace(
                Config("tok", "111", "222"),
                kg_enabled=True,
                kg_db_path=str(db_path),
                kg_refresh_hours=24,
            )
            built_event = threading.Event()
            caller_tid = threading.get_ident()
            worker_tids: list[int] = []

            def _builder(target_db: Path, repo: str, branch: str):
                worker_tids.append(threading.get_ident())
                stats = build_graph_from_dir(repo_dir, target_db, commit_sha="b" * 40, repository=repo, branch=branch)
                built_event.set()
                return stats

            started = refresh_knowledge_graph(enabled_cfg, background=True, builder_fn=_builder)
            self.assertTrue(started)
            self.assertTrue(built_event.wait(timeout=5.0))
            self.assertEqual(len(worker_tids), 1)
            self.assertNotEqual(worker_tids[0], caller_tid)
            self.assertTrue(db_path.is_file())

            # Wait briefly for finally block to release inflight flag, then verify fresh DB skips rebuild.
            time.sleep(0.05)
            self.assertFalse(refresh_knowledge_graph(enabled_cfg, background=False, builder_fn=_builder))
            self.assertEqual(len(worker_tids), 1)


class KnowledgeGraphQueryAndAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo_dir = Path(self._tmp.name) / "repo"
        self.db_path = Path(self._tmp.name) / "litellm_kg.db"
        _write_mini_repo(self.repo_dir)
        build_graph_from_dir(self.repo_dir, self.db_path, commit_sha="c" * 40)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_kg_lookup_path_existing_new_and_sanitized(self) -> None:
        status = kg_status(self.db_path)
        self.assertTrue(status["available"])
        self.assertEqual(status["commit_sha"], "c" * 40)

        res = kg_lookup_path(self.db_path, "litellm/litellm_core_utils/litellm_logging.py")
        self.assertTrue(res["available"])
        self.assertTrue(res["exists_in_main"])
        self.assertEqual(res["area"], "core_utils")
        self.assertIn("litellm/main.py", res["neighbors"]["imported_by"])
        self.assertTrue(any(t["path"].endswith("test_litellm_logging.py") for t in res["tests"]))
        # Untrusted docstring must be sanitized with redact() and discord_safe().
        self.assertNotIn("sk-secret123456789012345678901234", res["docstring"])
        self.assertIn("[redacted]", res["docstring"])
        self.assertNotIn("@everyone", res["docstring"])

        new_prov = kg_lookup_path(self.db_path, "litellm/llms/gnani/batches/jobs.py")
        self.assertTrue(new_prov["available"])
        self.assertFalse(new_prov["exists_in_main"])
        self.assertEqual(new_prov["area"], "provider")
        self.assertEqual(new_prov["provider"], "gnani")
        self.assertEqual(new_prov["endpoint"], "batches")
        sib_providers = {s["provider"] for s in new_prov["sibling_providers"]}
        self.assertIn("anthropic", sib_providers)
        self.assertIn("xai", sib_providers)
        self.assertTrue(any("transformation.py" in n for n in new_prov.get("placement_notes", [])))

        doc_lookup = kg_lookup_path(self.db_path, "litellm/llms/anthropic/batches/transformation.py")
        self.assertTrue(any("anthropic.md" in d["path"] for d in doc_lookup.get("docs", [])))

    def test_kg_where_should_covers_domains_with_live_examples(self) -> None:
        oai = kg_where_should(self.db_path, "add a new openai-compatible provider")
        self.assertTrue(oai["available"])
        self.assertEqual(oai["matches"][0]["id"], "openai_like_provider")
        self.assertIn("litellm/llms/openai_like/providers.json", oai["matches"][0]["expected_paths"])
        self.assertTrue(any("deepseek" in ex for ex in oai["matches"][0]["canonical_examples"]))

        standalone = kg_where_should(self.db_path, "new standalone provider batch transcription")
        self.assertEqual(standalone["matches"][0]["id"], "standalone_provider")
        self.assertTrue(any("anthropic/batches" in ex for ex in standalone["matches"][0]["canonical_examples"]))

        proxy = kg_where_should(self.db_path, "new proxy management endpoint route")
        self.assertEqual(proxy["matches"][0]["id"], "proxy_route")
        self.assertTrue(any("management_endpoints" in ex for ex in proxy["matches"][0]["canonical_examples"]))

        enterprise = kg_where_should(self.db_path, "enterprise sso audit log")
        self.assertEqual(enterprise["matches"][0]["id"], "enterprise_vs_oss")

    def test_kg_impact_detects_placement_missing_tests_and_dependents(self) -> None:
        impact = kg_impact(
            self.db_path,
            ["litellm/__init__.py", "litellm/llms/gnani/batches/jobs.py"],
        )
        self.assertTrue(impact["available"])
        check_kinds = {c["kind"] for c in impact["placement_checks"]}
        self.assertIn("provider_layout_missing_transformation", check_kinds)
        self.assertIn("provider_top_level_init_export", check_kinds)
        self.assertIn("missing_tests", check_kinds)

        clean_impact = kg_impact(
            self.db_path,
            ["litellm/integrations/prometheus.py", "tests/unit/integrations/test_prometheus.py"],
        )
        self.assertEqual(clean_impact["missing_tests"], [])
        self.assertEqual(clean_impact["placement_checks"], [])

        sdk_impact = kg_impact(
            self.db_path,
            ["litellm/integrations/websearch_interception/handler.py"],
        )
        self.assertIn("sdk_without_proxy", {c["kind"] for c in sdk_impact["placement_checks"]})

        ent_impact = kg_impact(
            self.db_path,
            ["litellm/enterprise/litellm_enterprise/audit_logs.py", "litellm/integrations/prometheus.py"],
        )
        self.assertIn("enterprise_oss_mixed_pr", {c["kind"] for c in ent_impact["placement_checks"]})

    def test_safe_noop_when_missing_or_disabled(self) -> None:
        missing_db = Path(self._tmp.name) / "does_not_exist.db"
        self.assertFalse(kg_status(missing_db)["available"])
        self.assertFalse(kg_lookup_path(missing_db, "litellm/main.py")["available"])
        self.assertFalse(kg_where_should(missing_db, "proxy route")["available"])
        self.assertFalse(kg_impact(missing_db, ["litellm/main.py"])["available"])
        self.assertIsNone(kg_bundle_overview(missing_db, ["litellm/main.py"]))

        corrupt_db = Path(self._tmp.name) / "corrupt.db"
        corrupt_db.write_text("not sqlite", encoding="utf-8")
        self.assertFalse(kg_lookup_path(corrupt_db, "litellm/main.py")["available"])

    def test_review_agent_wiring_tools_sdk_prompt_and_bundle(self) -> None:
        default_tool_names = {t["function"]["name"] for t in TOOLS}
        enabled_tool_names = {t["function"]["name"] for t in tool_definitions(kg_enabled=True)}
        enabled_prompt = build_system_prompt(kg_enabled=True)
        for name in ("kg_lookup_path", "kg_where_should", "kg_impact"):
            self.assertNotIn(name, default_tool_names)
            self.assertNotIn(name, SYSTEM_PROMPT)
            self.assertIn(name, enabled_tool_names)
            self.assertIn(name, _READ_ONLY_DEDUPE_TOOLS)
            self.assertIn(name, enabled_prompt)

        class _FakeSDK:
            RunContextWrapper = object

            @staticmethod
            def function_tool(name_override=None, **_kwargs):
                def deco(fn):
                    fn.name = name_override
                    return fn
                return deco

        sdk_names_off = {t.name for t in _sdk_tools(_FakeSDK())}
        self.assertTrue({"kg_lookup_path", "kg_where_should", "kg_impact"}.isdisjoint(sdk_names_off))
        sdk_names_on = {t.name for t in _sdk_tools(_FakeSDK(), kg_enabled=True)}
        self.assertTrue({"kg_lookup_path", "kg_where_should", "kg_impact"}.issubset(sdk_names_on))

        store = Store(Path(self._tmp.name) / "store.db")
        try:
            snap = Snapshot(
                number=99,
                title="feat(gnani): add batch jobs",
                head_sha="d" * 40,
                draft=False,
                merged=False,
                state="open",
                mergeable=True,
                mergeable_state="clean",
                author_login="alice",
                author_id=7,
                base_sha="e" * 40,
                reviews=[{"user": {"login": b}, "commit_id": "d" * 40, "state": "COMMENTED", "body": "ok"} for b in DEFAULT_REVIEW_BOTS],
                check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
                combined_state="success",
            )
            files = [{"filename": "litellm/llms/gnani/batches/jobs.py", "status": "added", "additions": 10, "deletions": 0, "patch": "+def x(): pass\n"}]

            cfg_on = replace(
                Config("tok", "111", "222", github_token="gh"),
                pr_review_enabled=True,
                review_channel_ids=("333",),
                review_model="openai/gpt-4o-mini",
                review_bot_logins=DEFAULT_REVIEW_BOTS,
                kg_enabled=True,
                kg_db_path=str(self.db_path),
            )
            ctx_on = ReviewContext(config=cfg_on, store=store, number=99, thread_id="900", snapshot=snap, files=files, post_to_discord=False)
            with mock.patch("aria.pr_review.review_planner._has_model_credentials", return_value=False):
                bundle_on = json.loads(tool_review_bundle(ctx_on, {}))
            self.assertIn("kg_overview", bundle_on)
            self.assertEqual(bundle_on["kg_overview"]["graph_version"], "c" * 12)

            lookup_out = json.loads(execute_tool(ctx_on, "kg_lookup_path", {"path": "litellm/llms/gnani/batches/jobs.py"}))
            self.assertTrue(lookup_out["available"])
            where_out = json.loads(execute_tool(ctx_on, "kg_where_should", {"feature": "new openai-compatible provider"}))
            self.assertTrue(where_out["available"])
            impact_out = json.loads(execute_tool(ctx_on, "kg_impact", {}))
            self.assertTrue(impact_out["available"])

            # Disabled KG returns safe no-op and omits kg_overview from bundle.
            cfg_off = replace(cfg_on, kg_enabled=False)
            ctx_off = ReviewContext(config=cfg_off, store=store, number=99, thread_id="900", snapshot=snap, files=files, post_to_discord=False)
            with mock.patch("aria.pr_review.review_planner._has_model_credentials", return_value=False):
                bundle_off = json.loads(tool_review_bundle(ctx_off, {}))
            self.assertNotIn("kg_overview", bundle_off)
            self.assertFalse(json.loads(execute_tool(ctx_off, "kg_impact", {}))["available"])
        finally:
            store.close()

    def test_config_parses_kg_env_vars(self) -> None:
        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222",
        }
        default_cfg = get_config(base_env)
        self.assertFalse(default_cfg.kg_enabled)
        self.assertFalse(replace(default_cfg, kg_db_path=str(self.db_path)).kg_active)
        self.assertEqual(default_cfg.kg_db_path, ".data/litellm_kg.db")
        self.assertEqual(default_cfg.kg_refresh_hours, 24)
        self.assertEqual(default_cfg.kg_branch, "main")

        enabled_cfg = get_config(base_env | {"KG_ENABLED": "true", "KG_DB_PATH": str(self.db_path)})
        self.assertTrue(enabled_cfg.kg_enabled)
        self.assertTrue(enabled_cfg.kg_active)

        custom_cfg = get_config(
            base_env
            | {
                "KG_ENABLED": "false",
                "KG_DB_PATH": "/tmp/custom_kg.db",
                "KG_REFRESH_HOURS": "12",
                "KG_BRANCH": "release/v1",
            }
        )
        self.assertFalse(custom_cfg.kg_enabled)
        self.assertEqual(custom_cfg.kg_db_path, "/tmp/custom_kg.db")
        self.assertEqual(custom_cfg.kg_refresh_hours, 12)
        self.assertEqual(custom_cfg.kg_branch, "release/v1")

        with self.assertRaises(ValueError):
            get_config(base_env | {"KG_ENABLED": "maybe"})
        with self.assertRaises(ValueError):
            get_config(base_env | {"KG_REFRESH_HOURS": "0"})
        with self.assertRaises(ValueError):
            get_config(base_env | {"KG_DB_PATH": ":memory:"})

    def test_main_loop_and_agent_loop_skip_kg_when_disabled_by_default(self) -> None:
        from aria.main import _run_loop
        from aria.pr_review.review_agent import Completion, run_agent_loop

        seen_tool_names: list[set[str]] = []

        def fake_complete(_model, _messages, tools, timeout=30):
            seen_tool_names.append({t["function"]["name"] for t in tools})
            return Completion("done", [], 10)

        run_agent_loop(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            model="mock/m",
            complete=fake_complete,
            execute=lambda _n, _a: "{}",
            max_steps=2,
            max_tokens=0,
            timeout_seconds=30,
        )
        run_agent_loop(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            model="mock/m",
            complete=fake_complete,
            execute=lambda _n, _a: "{}",
            max_steps=2,
            max_tokens=0,
            timeout_seconds=30,
            kg_enabled=True,
        )
        self.assertTrue({"kg_lookup_path", "kg_where_should", "kg_impact"}.isdisjoint(seen_tool_names[0]))
        self.assertTrue({"kg_lookup_path", "kg_where_should", "kg_impact"}.issubset(seen_tool_names[1]))

        store = Store(Path(self._tmp.name) / "loop_store.db")
        try:
            cfg = replace(
                Config("tok", "111", "222"),
                pr_review_enabled=True,
                review_channel_ids=("333",),
                review_model="openai/gpt-4o-mini",
                merged_weekly_enabled=False,
                announcements_enabled=False,
            )
            self.assertFalse(cfg.kg_enabled)
            stop_event = threading.Event()

            def _stop_after_first_tick(_delay=None):
                stop_event.set()
                return True

            with (
                mock.patch.object(stop_event, "wait", side_effect=_stop_after_first_tick),
                mock.patch("aria.main.poll_review_channels"),
                mock.patch("aria.pr_review.pr_review_agent.poll_review_thread_lifecycle"),
                mock.patch("aria.pr_review.pr_review_agent.poll_review_thread_commits"),
                mock.patch("aria.support.support_agent.refresh_knowledge_base"),
                mock.patch(
                    "aria.pr_review.kg_builder.refresh_knowledge_graph",
                    side_effect=AssertionError("must not schedule KG refresh when KG_ENABLED is false"),
                ),
            ):
                _run_loop(cfg, stop_event, store=store, gateway=None)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
