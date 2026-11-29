"""Offline stdlib-only tests for contributor_bot.difftool CLI and review agent tools."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from contributor_bot import difftool, review_agent
from contributor_bot.config import Config
from contributor_bot.store import Store


def _make_config(tmp_dir: str) -> Config:
    return Config(
        discord_token="discord-test-token",
        contributions_channel_id="222222222222222222",
        announcements_channel_id="222222222222222222",
        discord_application_id="100000000000000001",
        discord_guild_id="123456789012345678",
        github_repository="BerriAI/litellm",
        github_token="ghp_test_token",
        pr_review_enabled=True,
        state_file=str(Path(tmp_dir) / "state.json"),
        roles_db_path=str(Path(tmp_dir) / "state.db"),
    )


class DifftoolPureTests(unittest.TestCase):
    def test_classify_file_and_pr_summary_separates_noise(self) -> None:
        files = [
            {"filename": "docs/routing.md", "status": "modified", "additions": 4, "deletions": 1, "patch": "@@ -1 +1 @@\n+doc"},
            {"filename": "package-lock.json", "status": "modified", "additions": 500, "deletions": 200, "patch": "@@ -1 +1 @@\n+lock"},
            {"filename": "model_prices_and_context_window.json", "status": "modified", "additions": 40, "deletions": 0, "patch": "@@ -1 +1 @@\n+{}"},
            {"filename": "ui/__snapshots__/card.snap", "status": "modified", "additions": 20, "deletions": 10, "patch": "@@ -1 +1 @@\n+snap"},
            {"filename": "static/app.min.js", "status": "modified", "additions": 1, "deletions": 1, "patch": "@@ -1 +1 @@\n+var a=1;"},
            {"filename": "vendor/pkg/helper.go", "status": "added", "additions": 30, "deletions": 0, "patch": "@@ -0,0 +1 @@\n+package pkg"},
            {"filename": "assets/logo.png", "status": "added", "additions": 0, "deletions": 0, "patch": ""},
            {"filename": "tests/test_router.py", "status": "modified", "additions": 15, "deletions": 2, "patch": "@@ -1 +1 @@\n+def test_ok(): pass"},
            {"filename": "litellm/router.py", "status": "modified", "additions": 10, "deletions": 3, "patch": "@@ -1 +1 @@\n+x = 1"},
            {"filename": ".github/workflows/ci.yml", "status": "modified", "additions": 2, "deletions": 0, "patch": "@@ -1 +1 @@\n+run: pytest"},
            {"filename": "litellm/auto.py", "status": "added", "additions": 5, "deletions": 0, "patch": "@@ -0,0 +1,2 @@\n+# @generated DO NOT EDIT\n+X = 1"},
        ]
        summary = difftool.pr_summary(files)
        self.assertEqual(summary["total_files"], 11)
        self.assertEqual(summary["reviewable_files"], 4)
        self.assertEqual(summary["skipped_files"], 7)

        # Reviewable files ordered: code, test, config, docs.
        cats = [f["category"] for f in summary["files"]]
        self.assertEqual(cats, ["code", "test", "config", "docs"])
        self.assertEqual(summary["files"][0]["path"], "litellm/router.py")
        self.assertEqual(summary["files"][0]["language"], "python")

        skipped_by_path = {s["path"]: s["category"] for s in summary["skipped"]}
        self.assertEqual(skipped_by_path["package-lock.json"], "lockfile")
        self.assertEqual(skipped_by_path["model_prices_and_context_window.json"], "generated")
        self.assertEqual(skipped_by_path["ui/__snapshots__/card.snap"], "snapshot")
        self.assertEqual(skipped_by_path["static/app.min.js"], "minified")
        self.assertEqual(skipped_by_path["vendor/pkg/helper.go"], "vendor")
        self.assertEqual(skipped_by_path["assets/logo.png"], "binary")
        self.assertEqual(skipped_by_path["litellm/auto.py"], "generated")

    def test_pr_hunks_collapses_whitespace_large_deletions_and_trims_context(self) -> None:
        patch_lines = [
            "@@ -1,40 +1,22 @@ def handle():",
            " ctx1",
            " ctx2",
            " ctx3",
            " ctx4",
            "-old_ws =    1",
            "+old_ws = 1",
            " mid1",
            " mid2",
            " mid3",
            " mid4",
            " mid5",
            " mid6",
            "-real_old = 1",
            "+real_new = 2",
            " after1",
            " after2",
            " after3",
            " after4",
        ] + [f"-deleted_line_{i} = {i}" for i in range(15)] + [
            " tail1",
            " tail2",
            " tail3",
        ]
        files = [
            {
                "filename": "litellm/handler.py",
                "status": "modified",
                "additions": 2,
                "deletions": 17,
                "patch": "\n".join(patch_lines),
            },
            {
                "filename": "poetry.lock",
                "status": "modified",
                "additions": 300,
                "deletions": 100,
                "patch": "@@ -1 +1 @@\n+huge lock",
            },
        ]

        res = difftool.pr_hunks(files, "litellm/handler.py", context=1)
        self.assertFalse(res["skipped"])
        self.assertEqual(res["whitespace_collapsed"], 2)
        self.assertEqual(res["deletions_collapsed"], 15)
        self.assertIn("whitespace-only", res["diff"])
        self.assertIn("-15 deleted lines collapsed", res["diff"])
        self.assertIn("unchanged line(s) omitted", res["diff"])
        self.assertIn("+real_new = 2", res["diff"])
        self.assertNotIn("deleted_line_7", res["diff"])

        # Noisy lockfile skipped by default, readable when explicitly requested.
        lock_default = difftool.pr_hunks(files, "poetry.lock")
        self.assertTrue(lock_default["skipped"])
        self.assertEqual(lock_default["skip_reason"], "lockfile")
        lock_forced = difftool.pr_hunks(files, "poetry.lock", include_skipped=True)
        self.assertFalse(lock_forced["skipped"])
        self.assertIn("+huge lock", lock_forced["diff"])

    def test_extract_symbol_python_ast_and_generic_ts(self) -> None:
        py_source = "\n".join([
            "import os",
            "",
            "def helper(x: int) -> int:",
            "    return x + 1",
            "",
            "class Router:",
            "    @staticmethod",
            "    async def route(model: str) -> str:",
            "        return model.strip()",
            "",
            "    def other(self):",
            "        return None",
        ])
        sym_fn = difftool.extract_symbol(py_source, "litellm/router.py", "helper")
        self.assertTrue(sym_fn["found"])
        self.assertEqual(sym_fn["start_line"], 3)
        self.assertEqual(sym_fn["end_line"], 4)
        self.assertIn("3|def helper(x: int) -> int:", sym_fn["code"])

        sym_meth = difftool.extract_symbol(py_source, "litellm/router.py", "Router.route")
        self.assertTrue(sym_meth["found"])
        self.assertEqual(sym_meth["kind"], "async_function")
        self.assertEqual(sym_meth["start_line"], 7)  # includes @staticmethod decorator
        self.assertIn("7|    @staticmethod", sym_meth["code"])
        self.assertIn("8|    async def route", sym_meth["code"])

        missing = difftool.extract_symbol(py_source, "litellm/router.py", "nonexistent")
        self.assertFalse(missing["found"])
        self.assertIn("Router.route", missing["available_symbols"])

        ts_source = "\n".join([
            "export const x = 1;",
            "export async function fetchRoute(id: string) {",
            "  if (!id) {",
            "    return null;",
            "  }",
            "  return id;",
            "}",
            "export function other() { return 2; }",
        ])
        ts_sym = difftool.extract_symbol(ts_source, "ui/router.ts", "fetchRoute")
        self.assertTrue(ts_sym["found"])
        self.assertEqual(ts_sym["start_line"], 2)
        self.assertEqual(ts_sym["end_line"], 7)
        self.assertNotIn("other()", ts_sym["code"])

    def test_grep_changed_files_skips_noise_tracks_lines_and_caps_hits(self) -> None:
        files = [
            {
                "filename": "litellm/auth.py",
                "status": "modified",
                "additions": 3,
                "deletions": 0,
                "patch": "@@ -10,2 +10,4 @@ def check():\n keep\n+allowed_passthrough_routes = []\n+check_route(allowed_passthrough_routes)\n end",
            },
            {
                "filename": "package-lock.json",
                "status": "modified",
                "additions": 1,
                "deletions": 0,
                "patch": "@@ -1 +1 @@\n+allowed_passthrough_routes",
            },
        ]
        res = difftool.grep_changed_files(files, "allowed_passthrough_routes")
        self.assertEqual(res["files_searched"], 1)
        self.assertEqual(res["files_skipped"], 1)
        self.assertEqual(res["total_matches"], 2)
        self.assertEqual(res["hits"][0]["line"], 11)
        self.assertEqual(res["hits"][0]["kind"], "add")
        self.assertEqual(res["hits"][1]["line"], 12)

        # Invalid regex falls back safely to literal search.
        lit = difftool.grep_changed_files(files, "check_route(")
        self.assertTrue(lit.get("literal_fallback"))
        self.assertEqual(lit["total_matches"], 1)

    def test_cli_entry_point_and_benchmark_on_unified_diff(self) -> None:
        sample_diff = "\n".join([
            "diff --git a/litellm/router.py b/litellm/router.py",
            "--- a/litellm/router.py",
            "+++ b/litellm/router.py",
            "@@ -1,3 +1,4 @@",
            " def pick():",
            "-    return 1",
            "+    return 2",
            " # end",
            "diff --git a/package-lock.json b/package-lock.json",
            "--- a/package-lock.json",
            "+++ b/package-lock.json",
            "@@ -1,2 +1,20 @@",
        ] + [f"+  \"pkg-{i}\": \"1.0.{i}\"," for i in range(20)])

        with tempfile.TemporaryDirectory() as tmp:
            diff_path = Path(tmp) / "pr.diff"
            diff_path.write_text(sample_diff, encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = difftool.main(["--diff-file", str(diff_path), "pr_summary"])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["reviewable_files"], 1)
            self.assertEqual(summary["skipped_files"], 1)

            # Subprocess CLI smoke test: python -m contributor_bot.difftool benchmark
            proc = subprocess.run(
                [sys.executable, "-m", "contributor_bot.difftool", "--diff-file", str(diff_path), "benchmark"],
                capture_output=True,
                text=True,
                check=True,
            )
            bench = json.loads(proc.stdout)
            self.assertEqual(bench["skipped_files"], 1)
            self.assertLess(bench["summary_plus_code_hunks_est_tokens"], bench["raw_files_json_est_tokens"])


class DifftoolAgentIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_agent_tools_pr_summary_pr_hunks_symbol_grep_and_file_cache(self) -> None:
        head_sha = "a" * 40
        base_sha = "b" * 40
        py_src = "\n".join([
            "def first_fn():",
            "    return 'one'",
            "",
            "def second_fn():",
            "    return 'two'",
        ])
        encoded_src = base64.b64encode(py_src.encode("utf-8")).decode("ascii")

        ctx = review_agent.ReviewContext(
            config=self.config,
            store=self.store,
            number=999,
            thread_id="777",
            snapshot=SimpleNamespace(
                number=999,
                title="fix auth",
                body="",
                state="open",
                draft=False,
                merged=False,
                mergeable=True,
                mergeable_state="clean",
                head_sha=head_sha,
                base_sha=base_sha,
                author_login="alice",
                author_id=123,
                reviews=[],
                comments=[],
                threads=[],
                check_runs=[],
                combined_state="success",
            ),
            files=[
                {
                    "filename": "litellm/auth.py",
                    "status": "modified",
                    "additions": 2,
                    "deletions": 1,
                    "patch": "@@ -1,3 +1,4 @@\n def first_fn():\n-    return 'zero'\n+    return 'one'\n ",
                },
                {
                    "filename": "yarn.lock",
                    "status": "modified",
                    "additions": 400,
                    "deletions": 200,
                    "patch": "@@ -1 +1 @@\n+lockdata",
                },
            ],
        )

        # 1. pr_summary
        summ = json.loads(review_agent.execute_tool(ctx, "pr_summary", {}))
        self.assertEqual(summ["reviewable_files"], 1)
        self.assertEqual(summ["skipped_files"], 1)

        # 2. pr_hunks
        hunks = json.loads(review_agent.execute_tool(ctx, "pr_hunks", {"path": "litellm/auth.py", "context": 1}))
        self.assertIn("+    return 'one'", hunks["diff"])
        lock_hunks = json.loads(review_agent.execute_tool(ctx, "pr_hunks", {"path": "yarn.lock"}))
        self.assertTrue(lock_hunks["skipped"])

        # 3. symbol caches GitHub content fetch once per (path, ref) across multiple calls
        fetch_calls = 0

        def fake_get_json(_url, _token, **_kw):
            nonlocal fetch_calls
            fetch_calls += 1
            return {"encoding": "base64", "content": encoded_src}

        with mock.patch.object(review_agent, "github_get_json", side_effect=fake_get_json):
            sym1 = json.loads(review_agent.execute_tool(ctx, "symbol", {"path": "litellm/auth.py", "name": "first_fn", "ref": "head"}))
            sym2 = json.loads(review_agent.execute_tool(ctx, "symbol", {"path": "litellm/auth.py", "name": "second_fn", "ref": "head"}))
            full_read = json.loads(review_agent.execute_tool(ctx, "read_file", {"path": "litellm/auth.py", "ref": "head"}))

        self.assertEqual(fetch_calls, 1)
        self.assertTrue(sym1["found"])
        self.assertTrue(sym2["found"])
        self.assertIn("second_fn", sym2["code"])
        self.assertIn("first_fn", full_read["text"])

        # 4. grep uses cached head content and finds second_fn even outside the diff patch!
        grep_res = json.loads(review_agent.execute_tool(ctx, "grep", {"pattern": "second_fn"}))
        self.assertEqual(grep_res["total_matches"], 1)
        self.assertEqual(grep_res["hits"][0]["line"], 4)
        self.assertEqual(grep_res["hits"][0]["kind"], "file")

        # 5. review_bundle includes compact pr_summary metadata
        bundle = json.loads(review_agent.execute_tool(ctx, "review_bundle", {}))
        self.assertEqual(bundle["pr_summary"]["reviewable_files"], 1)
        self.assertEqual(bundle["pr_summary"]["skipped_files"], 1)

        # 6. TOOLS includes all four difftool entries
        tool_names = {t["function"]["name"] for t in review_agent.TOOLS}
        self.assertTrue({"pr_summary", "pr_hunks", "symbol", "grep"}.issubset(tool_names))


if __name__ == "__main__":
    unittest.main()
