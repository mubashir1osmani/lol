"""Offline regression tests for the Aria review rubric, new tools, gates, .md house rule, and evals."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from contributor_bot import api, review_agent, triggers
from contributor_bot.config import Config
from contributor_bot.difftool import (
    compute_lint_delta,
    extract_call_sites_and_counterparts,
    parse_lint_counts,
)
from contributor_bot.review_agent import (
    SYSTEM_PROMPT,
    ReviewContext,
    tool_find_callers,
    tool_lint_delta,
    tool_repo_rules,
    tool_sibling_layout,
    tool_submit_verdict,
)
from contributor_bot.review_github import Snapshot
from contributor_bot.review_planner import plan_pr_risk_map
from contributor_bot.reviews import (
    SEVERITY_NIT,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    assess_gate,
    deterministic_risk_map,
    extract_pr_template_kept_lines,
    is_clean_merge_diff,
    merge_risk_maps,
    resolve_verdict,
    scan_md_files,
    scan_patch_inline_imports,
    summarize_ci,
    verify_findings,
)
from contributor_bot.store import Store
from evals.review_evals import (
    EVAL_CASES,
    EVAL_CASES_BY_PR,
    check_risk_map_coverage,
    estimate_cost_usd,
    score_eval_case,
)

HEAD_SHA = "f20aaf06c6dd2168212440683f4f476fc3faff02"
BASE_SHA = "df4bea34ab489b174f10a378ba95226f7fdc6246"
PRE_MERGE_SHA = "11" * 20
BOTS = ("cursor[bot]", "greptile-apps[bot]", "veria-ai[bot]")


def _test_config(**overrides) -> Config:
    base = replace(
        Config("discord-test-token", "100", "200", github_token="ghp_testtoken1234567890"),
        github_repository="BerriAI/litellm",
        pr_review_enabled=True,
        review_channel_ids=("100",),
        review_bot_logins=BOTS,
        review_maintainer_role_id="999",
        discord_guild_id="200",
    )
    return replace(base, **overrides) if overrides else base


def _make_snapshot(**overrides) -> Snapshot:
    defaults = dict(
        number=50744,
        title="fix(security): mask sensitive values inside nested dicts/lists",
        head_sha=HEAD_SHA,
        draft=False,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login="contributor",
        author_id=12345,
        base_sha=BASE_SHA,
        reviews=[],
        comments=[],
        threads=[],
        check_runs=[],
        combined_state=None,
        workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
        equivalent_head_shas=(HEAD_SHA,),
        pr_template_kept_lines=("[insert handwritten description here]",),
        diff="",
        body="[insert handwritten description here]\nFixes secret leaks in nested dicts.",
    )
    defaults.update(overrides)
    return Snapshot(**defaults)


class MdHouseRuleTests(unittest.TestCase):
    """Maintainer rule: contributors should never add or change .md files at all (zero exemptions)."""

    def test_scan_md_files_flags_all_md_paths_without_exemptions(self) -> None:
        files = [
            {"filename": "AGENTS.md", "status": "modified"},
            {"filename": ".github/PULL_REQUEST_TEMPLATE/general.md", "status": "modified"},
            {"filename": "docs/my-website/docs/guide.md", "status": "added"},
            {"filename": "README.md", "status": "modified"},
            {"filename": "NOTES.md", "status": "added"},
            {"filename": "OLD.md", "status": "removed"},
        ]
        found = scan_md_files(files)
        flagged_paths = [f["path"] for f in found]
        self.assertEqual(
            flagged_paths,
            [
                "AGENTS.md",
                ".github/PULL_REQUEST_TEMPLATE/general.md",
                "docs/my-website/docs/guide.md",
                "README.md",
                "NOTES.md",
            ],
        )
        self.assertTrue(all(f["rule"] == "no_md_files" for f in found))
        gate = assess_gate(
            bots=("cursor[bot]",),
            head_sha=HEAD_SHA,
            draft=False,
            merged=False,
            state="open",
            mergeable=True,
            mergeable_state="clean",
            reviews=[{"user": {"login": "cursor[bot]"}, "commit_id": HEAD_SHA, "state": "COMMENTED", "body": "ok"}],
            comments=[],
            threads=[],
            check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
            combined_state="success",
            workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
        )
        verdict, ready, bullets = resolve_verdict(
            gate,
            requested_verdict=VERDICT_LOOKS_GOOD,
            findings=[],
            deterministic_findings=found,
        )
        self.assertEqual(verdict, VERDICT_NEEDS_WORK)
        self.assertFalse(ready)
        self.assertTrue(any("AGENTS.md" in b for b in bullets))

    def test_verify_findings_never_drops_md_house_rule_findings(self) -> None:
        findings = [
            {
                "severity": "blocker",
                "path": "AGENTS.md",
                "line": 1,
                "rule": "no_md_files",
                "text": "Remove AGENTS.md; contributors should not modify markdown files.",
            },
            {
                "severity": "blocker",
                "path": "litellm/proxy/credential_endpoints/endpoints.py",
                "line": 977,
                "text": "update_credential only restores top-level masked values so nested secrets are overwritten with literal stars on credential edit.",
                "evidence": {"quote": "for k, v in data.items():"},
            },
            {
                "severity": "blocker",
                "path": "litellm/proxy/auth/user_api_key_auth.py",
                "line": 42,
                "text": "TeamNotFoundError blocks the sentinel litellm-dashboard team id and breaks every Admin UI request with HTTP 404.",
                "evidence": {"quote": "raise TeamNotFoundError(team_id)"},
            },
            {
                "severity": "bug",
                "path": "litellm/a.py",
                "line": 10,
                "text": "Bug A breaks caller X when optional payload field is omitted during streaming completion fallback handling.",
                "evidence": {"quote": "return payload['x']"},
            },
            {
                "severity": "bug",
                "path": "litellm/b.py",
                "line": 20,
                "text": "Bug B fails when timeout is None because comparison raises TypeError before the default timeout is applied.",
                "evidence": {"quote": "if timeout < 1:"},
            },
            {
                "severity": "bug",
                "path": "litellm/c.py",
                "line": 30,
                "text": "Bug C leaks pooled session connections on cancellation because close is skipped outside finally block here.",
                "evidence": {"quote": "await session.close()"},
            },
            {
                "severity": "nit",
                "path": "litellm/d.py",
                "line": 40,
                "text": "Minor naming nit that should be pruned because there are already two code blockers present here.",
                "evidence": {"quote": "x = 1"},
            },
        ]
        head_files = {
            "litellm/proxy/credential_endpoints/endpoints.py": "\n" * 976 + "for k, v in data.items():\n",
            "litellm/proxy/auth/user_api_key_auth.py": "\n" * 41 + "raise TeamNotFoundError(team_id)\n",
            "litellm/a.py": "\n" * 9 + "return payload['x']\n",
            "litellm/b.py": "\n" * 19 + "if timeout < 1:\n",
            "litellm/c.py": "\n" * 29 + "await session.close()\n",
            "litellm/d.py": "\n" * 39 + "x = 1\n",
        }
        res = verify_findings(findings, head_files=head_files, strict_word_count=True)
        kept_paths = [f["path"] for f in res["kept"]]
        self.assertIn("AGENTS.md", kept_paths)
        self.assertEqual(kept_paths[0], "litellm/proxy/credential_endpoints/endpoints.py")
        self.assertNotIn("litellm/d.py", kept_paths)
        self.assertEqual(res["dropped"], [])

    def test_prompt_and_standards_clearly_state_md_house_rule_reason(self) -> None:
        standards_path = Path(__file__).resolve().parent.parent / "review_standards" / "LITELLM_STANDARDS.md"
        standards_text = standards_path.read_text(encoding="utf-8")
        for doc in (SYSTEM_PROMPT, standards_text):
            lower = doc.lower()
            self.assertIn(".md", lower)
            self.assertIn("contributors", lower)
            self.assertIn("agents.md", lower)
            self.assertIn(".github/", lower)
            self.assertIn("docs/", lower)


class Section0RemovedFalseRulesTests(unittest.TestCase):
    """Verify removed/downgraded false rules from Rubric Section 0."""

    def test_inline_imports_advisory_nit_only_and_skipped_in_tests(self) -> None:
        prod_nits = scan_patch_inline_imports(
            "litellm/proxy/foo.py",
            "@@ -10,2 +10,5 @@ def bar():\n+    import json\n+    return json.dumps({})\n",
        )
        test_nits = scan_patch_inline_imports(
            "tests/test_litellm/test_foo.py",
            "@@ -1,2 +1,5 @@ def test_bar():\n+    from litellm.proxy import foo\n+    assert foo\n",
        )
        self.assertEqual(len(prod_nits), 1)
        self.assertEqual(prod_nits[0]["path"], "litellm/proxy/foo.py")
        self.assertEqual(prod_nits[0]["severity"], SEVERITY_NIT)
        self.assertEqual(test_nits, [])

    def test_verify_findings_drops_plc0415_inline_test_import_cast_ok_and_template_placeholder(self) -> None:
        template_text = (
            "## Title\n"
            "<!-- Leave this placeholder as-is if not needed -->\n"
            "[insert handwritten description here]\n"
        )
        kept_lines = extract_pr_template_kept_lines(template_text)
        self.assertIn("[insert handwritten description here]", kept_lines)

        findings = [
            {
                "severity": "bug",
                "path": "litellm/litellm_core_utils/litellm_logging.py",
                "line": 10,
                "text": "Replace typing.cast with isinstance check to satisfy LIT006 lint discipline rule in this file.",
                "evidence": {
                    "quote": "x = cast(dict, data)  # cast-ok: validated dict",
                    "lint_delta": "LIT006: 5 -> 5",
                },
            },
            {
                "severity": "bug",
                "path": "tests/test_litellm/test_logging.py",
                "line": 2,
                "text": "Move inline import to top of file to comply with PLC0415 ruff lint rule.",
                "evidence": {"quote": "from litellm import litellm_logging"},
            },
            {
                "severity": "blocker",
                "path": "litellm/litellm_core_utils/litellm_logging.py",
                "line": 1,
                "text": "PR description still contains placeholder [insert handwritten description here] and should be replaced.",
            },
        ]
        head_files = {
            "litellm/litellm_core_utils/litellm_logging.py": "\n" * 9 + "x = cast(dict, data)  # cast-ok: validated dict\n",
            "tests/test_litellm/test_logging.py": "\nfrom litellm import litellm_logging\n",
        }
        res = verify_findings(
            findings,
            head_files=head_files,
            pr_template_kept_lines=kept_lines,
        )
        self.assertEqual(res["kept"], [])
        self.assertEqual(len(res["dropped"]), 3)


class ReviewGateAndActionsTests(unittest.TestCase):
    """Actions workflow runs (action_required / missing) and clean merge commit equivalence."""

    def test_summarize_ci_detects_action_required_and_missing_actions(self) -> None:
        kind_ar, names_ar = summarize_ci(
            [],
            None,
            workflow_runs=[
                {"name": "CI Tests", "status": "completed", "conclusion": "action_required"},
            ],
        )
        self.assertEqual(kind_ar, "action_required")
        self.assertEqual(names_ar, ("CI Tests",))

        kind_none, _ = summarize_ci([], None, workflow_runs=[])
        self.assertEqual(kind_none, "no_actions")

    def test_assess_gate_blocks_action_required_and_honors_clean_merge_bot_reviews(self) -> None:
        bot_reviews = [
            {"user": {"login": "cursor[bot]"}, "commit_id": PRE_MERGE_SHA, "state": "COMMENTED", "body": "No issues."},
        ]
        gate_blocked = assess_gate(
            bots=("cursor[bot]",),
            head_sha=HEAD_SHA,
            draft=False,
            merged=False,
            state="open",
            mergeable=True,
            mergeable_state="clean",
            reviews=bot_reviews,
            comments=[],
            threads=[],
            check_runs=[],
            combined_state=None,
            workflow_runs=[{"name": "Unit Tests", "status": "completed", "conclusion": "action_required"}],
            equivalent_head_shas=(HEAD_SHA, PRE_MERGE_SHA),
        )
        self.assertFalse(gate_blocked.ready)
        self.assertTrue(any("approval" in r.lower() or "action_required" in r.lower() for r in gate_blocked.reasons))
        self.assertTrue(all(bg.reviewed_head for bg in gate_blocked.bots))

        gate_ready = assess_gate(
            bots=("cursor[bot]",),
            head_sha=HEAD_SHA,
            draft=False,
            merged=False,
            state="open",
            mergeable=True,
            mergeable_state="clean",
            reviews=bot_reviews,
            comments=[],
            threads=[],
            check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
            combined_state="success",
            workflow_runs=[{"name": "Unit Tests", "status": "completed", "conclusion": "success"}],
            equivalent_head_shas=(HEAD_SHA, PRE_MERGE_SHA),
        )
        self.assertTrue(gate_ready.ready)

    def test_is_clean_merge_diff(self) -> None:
        base_files = [{"filename": "litellm/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+new\n"}]
        same_merge = [{"filename": "litellm/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+new\n"}]
        extra_edit = [
            {"filename": "litellm/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+new\n"},
            {"filename": "litellm/b.py", "status": "modified", "patch": "@@ -1 +1 @@\n+oops\n"},
        ]
        self.assertTrue(is_clean_merge_diff(same_merge, base_files))
        self.assertFalse(is_clean_merge_diff(extra_edit, base_files))


class TriggerPermissionCircuitBreakerTests(unittest.TestCase):
    """Ensure 403 / missing write scopes skip trigger comments without warning spam."""

    def setUp(self) -> None:
        triggers.reset_trigger_permission_cache()
        api.reset_github_token_scopes()

    def tearDown(self) -> None:
        triggers.reset_trigger_permission_cache()
        api.reset_github_token_scopes()

    def test_403_breaks_immediately_caches_and_emits_no_warning_spam(self) -> None:
        cfg = _test_config(github_actor_token="ghp_readonly_test_token_403")
        snap = _make_snapshot(reviews=[], comments=[])
        post_calls: list[str] = []
        notes: list[str] = []

        def fake_post(repo, number, token, body):
            post_calls.append(body)
            raise RuntimeError("api.github.com returned HTTP 403")

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            with (
                mock.patch("contributor_bot.triggers.gather_snapshot", return_value=snap),
                mock.patch("contributor_bot.triggers.post_issue_comment", side_effect=fake_post),
                self.assertLogs(level=logging.INFO) as captured,
            ):
                triggered_1 = triggers.apply_triggers(cfg, store, 50744, notes.append)
                triggered_2 = triggers.apply_triggers(cfg, store, 50744, notes.append)

        self.assertEqual(triggered_1, [])
        self.assertEqual(triggered_2, [])
        self.assertEqual(len(post_calls), 1)
        warnings_or_worse = [rec for rec in captured.records if rec.levelno >= logging.WARNING]
        self.assertEqual(warnings_or_worse, [])

    def test_oauth_scopes_without_write_skips_with_zero_posts(self) -> None:
        token = "ghp_scoped_read_only_token"
        fake_req = SimpleNamespace(
            host="api.github.com",
            headers={"Authorization": f"Bearer {token}"},
            get_header=lambda k, default=None: f"Bearer {token}" if k.lower() == "authorization" else default,
        )
        fake_headers = {"X-OAuth-Scopes": "read:org, user:email"}
        api._record_github_oauth_scopes(fake_req, fake_headers)

        cfg = _test_config(github_actor_token=token)
        snap = _make_snapshot(reviews=[], comments=[])

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            with (
                mock.patch("contributor_bot.triggers.gather_snapshot", return_value=snap),
                mock.patch("contributor_bot.triggers.post_issue_comment") as post_mock,
            ):
                triggered = triggers.apply_triggers(cfg, store, 50744, lambda _msg: None)

        self.assertEqual(triggered, [])
        post_mock.assert_not_called()


class DifftoolAndNewToolsTests(unittest.TestCase):
    """Test AST helpers and the 4 new read-only review tools."""

    def setUp(self) -> None:
        review_agent._REPO_RULES_FILE_CACHE.clear()

    def test_extract_call_sites_and_counterparts(self) -> None:
        source = (
            "def _kept_value(v):\n"
            "    return v == '****'\n\n"
            "def get_credential(cred):\n"
            "    return mask_sensitive_values(cred)\n\n"
            "def update_credential(old, new):\n"
            "    if _kept_value(new.get('key')):\n"
            "        return old\n"
            "    return new\n"
        )
        info = extract_call_sites_and_counterparts(
            source,
            "litellm/proxy/credential_endpoints/endpoints.py",
            "mask_sensitive_values",
        )
        self.assertEqual(len(info["call_sites"]), 1)
        self.assertEqual(info["call_sites"][0]["enclosing"], "get_credential")
        counterpart_names = [c["name"] for c in info["counterparts"]]
        self.assertIn("update_credential", counterpart_names)
        self.assertIn("_kept_value", counterpart_names)

    def test_parse_and_compute_lint_delta(self) -> None:
        base_out = "a.py:1: LIT006 cast used\na.py:2: LIT006 cast used\n"
        head_out = "a.py:1: LIT006 cast used\na.py:2: LIT006 cast used\na.py:3: T001 bad test\n"
        base_counts = parse_lint_counts(base_out)
        head_counts = parse_lint_counts(head_out)
        self.assertEqual(base_counts, {"LIT006": 2})
        delta = compute_lint_delta(base_counts, head_counts)
        self.assertEqual(delta["counts"]["LIT006"], {"base": 2, "head": 2, "delta": 0})
        self.assertEqual(delta["counts"]["T001"], {"base": 0, "head": 1, "delta": 1})
        self.assertIn("T001", delta["increased"])
        self.assertNotIn("LIT006", delta["increased"])

    def test_tool_find_callers_local_git_mirror_and_github_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "mirror"
            (repo_dir / "litellm" / "proxy").mkdir(parents=True)
            endpoints_src = (
                "def get_cred(c):\n"
                "    return mask_sensitive_values(c)\n\n"
                "def update_credential(old, new):\n"
                "    return old if new == '****' else new\n"
            )
            (repo_dir / "litellm" / "proxy" / "endpoints.py").write_text(endpoints_src, encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo_dir, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
            subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)
            mirror_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

            cfg = _test_config(litellm_mirror_path=str(repo_dir))
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(config=cfg, store=store, number=50744, thread_id="1", post_to_discord=False)
            ctx.snapshot = _make_snapshot(base_sha=mirror_sha)

            res = json.loads(tool_find_callers(ctx, {"symbol": "mask_sensitive_values"}))
            self.assertEqual(res["source"], "git_mirror")
            self.assertEqual(len(res["callers"]), 1)
            self.assertEqual(res["callers"][0]["path"], "litellm/proxy/endpoints.py")
            counterpart_names = [c["name"] for c in res["callers"][0]["counterparts"]]
            self.assertIn("update_credential", counterpart_names)

            ctx_gh = ReviewContext(
                config=_test_config(litellm_mirror_path=""),
                store=store,
                number=50744,
                thread_id="1",
                post_to_discord=False,
            )
            ctx_gh.snapshot = _make_snapshot()
            gh_payload = {
                "items": [
                    {
                        "path": "litellm/proxy/endpoints.py",
                        "text_matches": [{"fragment": "return mask_sensitive_values(c)"}],
                    }
                ]
            }
            with (
                mock.patch("contributor_bot.review_agent._github_get_with_accept", return_value=gh_payload),
                mock.patch("contributor_bot.review_agent._raw_file_text", return_value=(endpoints_src, None)),
            ):
                res_gh = json.loads(tool_find_callers(ctx_gh, {"symbol": "mask_sensitive_values"}))
            self.assertEqual(res_gh["source"], "github_code_search")
            self.assertEqual(res_gh["callers"][0]["path"], "litellm/proxy/endpoints.py")

    def test_tool_repo_rules_populates_rules_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(config=_test_config(), store=store, number=50744, thread_id="1", post_to_discord=False)
            ctx.snapshot = _make_snapshot()

            def fake_raw(_ctx, path, _ref):
                if path == "litellm/scripts/check_type_discipline.py":
                    return ("LIT006 = 'cast() requires # cast-ok: <reason>'\n", None)
                return (None, "not found")

            with mock.patch("contributor_bot.review_agent._raw_file_text", side_effect=fake_raw):
                res = json.loads(tool_repo_rules(ctx, {"topic": "LIT006"}))
            self.assertEqual(res["topic"], "LIT006")
            self.assertTrue(any("cast-ok" in r["lines"] for r in res["excerpts"]))
            self.assertIn("cast-ok", ctx.rules_corpus)

            res_md = json.loads(tool_repo_rules(ctx, {"topic": "md_files"}))
            self.assertTrue(any("no exemptions" in r["lines"].lower() for r in res_md["excerpts"]))

    def test_tool_lint_delta_runs_checker_and_tracks_base_vs_head_counts(self) -> None:
        checker_script = (
            "import sys\n"
            "for p in sys.argv[1:]:\n"
            "    for idx, line in enumerate(open(p), 1):\n"
            "        if 'cast(' in line and 'cast-ok' not in line:\n"
            "            print(f'{p}:{idx}: LIT006 raw cast')\n"
        )
        base_src = "x = cast(int, a)\n"
        head_same_src = "x = cast(int, a)\ny = cast(dict, b)  # cast-ok: validated\n"
        head_worse_src = "x = cast(int, a)\ny = cast(dict, b)\n"

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(config=_test_config(), store=store, number=50744, thread_id="1", post_to_discord=False)
            ctx.snapshot = _make_snapshot()

            def fake_raw_same(_ctx, path, ref):
                if path == "litellm/scripts/check_type_discipline.py":
                    return (checker_script, None)
                if ref == "base":
                    return (base_src, None)
                return (head_same_src, None)

            with mock.patch("contributor_bot.review_agent._raw_file_text", side_effect=fake_raw_same):
                res_same = json.loads(
                    tool_lint_delta(ctx, {"path": "litellm/litellm_core_utils/litellm_logging.py", "checker": "type_discipline"})
                )
            self.assertEqual(res_same["counts"]["LIT006"], {"base": 1, "head": 1, "delta": 0})
            self.assertEqual(res_same["increased"], {})

            ctx2 = ReviewContext(config=_test_config(), store=store, number=50744, thread_id="1", post_to_discord=False)
            ctx2.snapshot = _make_snapshot()

            def fake_raw_worse(_ctx, path, ref):
                if path == "litellm/scripts/check_type_discipline.py":
                    return (checker_script, None)
                if ref == "base":
                    return (base_src, None)
                return (head_worse_src, None)

            with mock.patch("contributor_bot.review_agent._raw_file_text", side_effect=fake_raw_worse):
                res_worse = json.loads(
                    tool_lint_delta(ctx2, {"path": "litellm/litellm_core_utils/litellm_logging.py", "checker": "type_discipline"})
                )
            self.assertEqual(res_worse["counts"]["LIT006"], {"base": 1, "head": 2, "delta": 1})
            self.assertIn("LIT006", res_worse["increased"])

    def test_tool_sibling_layout_reports_canonical_batch_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(config=_test_config(), store=store, number=54805, thread_id="1", post_to_discord=False)
            ctx.snapshot = _make_snapshot(number=54805)

            def fake_get(url, _token, pace=True):
                if "litellm/llms/xai/batches" in url:
                    return [
                        {"name": "__init__.py", "path": "litellm/llms/xai/batches/__init__.py", "type": "file"},
                        {"name": "transformation.py", "path": "litellm/llms/xai/batches/transformation.py", "type": "file"},
                    ]
                return []

            def fake_raw(_ctx, path, _ref):
                if path == "litellm/batches/main.py":
                    return ("@client\ndef create_batch():\n    pass\n", None)
                if path == "litellm/utils.py":
                    return ("def get_provider_batches_config(provider):\n    return None\n", None)
                if path == "litellm/llms/xai/batches/transformation.py":
                    return ("class XAIBatchesConfig:\n    def transform_batch(self):\n        pass\n", None)
                return (None, "not found")

            with (
                mock.patch("contributor_bot.review_agent.github_get_json", side_effect=fake_get),
                mock.patch("contributor_bot.review_agent._raw_file_text", side_effect=fake_raw),
            ):
                res = json.loads(tool_sibling_layout(ctx, {"endpoint": "batches"}))
            self.assertEqual(res["endpoint"], "batches")
            self.assertTrue(any(s["dir"] == "litellm/llms/xai/batches" for s in res["siblings"]))
            self.assertTrue(res["client_entrypoints"])


class VerifierAndSubmitVerdictTests(unittest.TestCase):
    """Test strict verifier anchoring, summary routing, and one-time word-count resubmit."""

    def test_submit_verdict_requests_one_time_resubmit_then_truncates_on_second_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(
                config=_test_config(),
                store=store,
                number=50744,
                thread_id="1",
                post_to_discord=False,
                strict_rubric_verifier=True,
            )
            ctx.snapshot = _make_snapshot()
            ctx.files = []
            ctx.raw_file_cache[("litellm/proxy/credential_endpoints/endpoints.py", "head")] = (
                "\n" * 976 + "for k, v in data.items():\n",
                None,
            )

            too_long = (
                "update_credential only restores top-level masked keys so nested secrets returned as literal "
                "stars by mask_sensitive_values will be permanently written back to the database as stars "
                "whenever any user edits an existing credential in the dashboard."
            )
            findings = [
                {
                    "severity": "blocker",
                    "path": "litellm/proxy/credential_endpoints/endpoints.py",
                    "line": 977,
                    "text": too_long,
                    "evidence": {"quote": "for k, v in data.items():"},
                },
                {
                    "severity": "blocker",
                    "scope": "summary",
                    "path": "litellm/litellm_core_utils/litellm_logging.py",
                    "line": 1,
                    "text": "GitHub Actions workflows require maintainer approval before CI runs.",
                },
            ]
            first = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_NEEDS_WORK, "findings": findings}))
            self.assertTrue(first.get("resubmit_required"))
            self.assertFalse(ctx.verdict_posted)

            second = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_NEEDS_WORK, "findings": findings}))
            self.assertFalse(second.get("resubmit_required", False))
            self.assertTrue(ctx.verdict_posted)
            self.assertTrue(any("Actions" in r or "approval" in r for r in second.get("reasons") or ()))
            self.assertLessEqual(len(ctx.verdict_findings[0]["text"].split()), 25)

    def test_verify_findings_drops_anchor_mismatch(self) -> None:
        head_files = {"litellm/foo.py": "line1\nline2\nline3\nline4\nline5\n"}
        findings = [
            {
                "severity": "bug",
                "path": "litellm/foo.py",
                "line": 2,
                "text": "Calling nonexistent_helper here raises NameError at runtime when fallback path is triggered.",
                "evidence": {"quote": "nonexistent_helper()"},
            }
        ]
        res = verify_findings(findings, head_files=head_files)
        self.assertEqual(res["kept"], [])
        self.assertEqual(len(res["dropped"]), 1)
        self.assertIn("anchor mismatch", res["dropped"][0]["reason"])


class RiskPlannerAndEvalsTests(unittest.TestCase):
    """Test Haiku risk planner union-merge safety and all 6 pinned eval cases."""

    def test_merge_risk_maps_is_additive_only(self) -> None:
        base = deterministic_risk_map(
            "fix(security): mask sensitive values inside nested dicts",
            [{"filename": "litellm/litellm_core_utils/litellm_logging.py", "status": "modified", "patch": ""}],
        )
        merged_empty = merge_risk_maps(base, {})
        self.assertEqual(merged_empty["checks_required"], base["checks_required"])

        merged_extra = merge_risk_maps(base, {"checks_required": ["lifetime"], "inverse_paths_hint": ["decrypt"]})
        self.assertIn("shared_helper", merged_extra["checks_required"])
        self.assertIn("round_trip", merged_extra["checks_required"])
        self.assertIn("lifetime", merged_extra["checks_required"])
        self.assertIn("decrypt", merged_extra["inverse_paths_hint"])

    def test_plan_pr_risk_map_falls_back_gracefully_without_sdk(self) -> None:
        snap = _make_snapshot()
        files = [{"filename": "litellm/litellm_core_utils/litellm_logging.py", "status": "modified", "patch": ""}]

        def failing_complete(*_a, **_kw):
            raise RuntimeError("offline")

        rm = plan_pr_risk_map(
            _test_config(),
            title=snap.title,
            body=snap.body,
            files=files,
            pr_number=50744,
            complete_fn=failing_complete,
        )
        self.assertIn("shared_helper", rm["checks_required"])
        self.assertIn("round_trip", rm["checks_required"])

    def test_all_six_eval_cases_have_risk_map_coverage_and_scoring(self) -> None:
        self.assertEqual(len(EVAL_CASES), 6)
        self.assertEqual(
            set(EVAL_CASES_BY_PR.keys()),
            {50744, 54805, 35492, 36837, 38113, 48213},
        )
        for case in EVAL_CASES:
            ok, details = check_risk_map_coverage(case)
            self.assertTrue(ok, f"PR #{case.pr_number} missing risk checks: {details['missing']}")

        case_50744 = EVAL_CASES_BY_PR[50744]
        good_50744 = [
            {
                "severity": "blocker",
                "path": "litellm/proxy/credential_endpoints/endpoints.py",
                "line": 977,
                "text": "update_credential only restores top-level masked values so nested secrets are overwritten with literal '****' on edit.",
            }
        ]
        score_good = score_eval_case(case_50744, good_50744, cost_usd=0.22)
        self.assertTrue(score_good.passed)
        self.assertTrue(score_good.under_budget)

        bad_50744 = good_50744 + [
            {
                "severity": "suggestion",
                "path": "litellm/litellm_core_utils/litellm_logging.py",
                "line": 12,
                "text": "Remove typing.cast to fix LIT006 or only mask in guardrails.",
            }
        ]
        score_bad = score_eval_case(case_50744, bad_50744, cost_usd=0.22)
        self.assertFalse(score_bad.passed)
        self.assertTrue(score_bad.forbidden_hits)

        case_54805 = EVAL_CASES_BY_PR[54805]
        gnani_findings_only_code = [
            {
                "severity": "blocker",
                "path": "litellm/llms/gnani/batches/jobs.py",
                "line": 44,
                "text": "send closure captures a stale pooled httpx client and leaks raw httpx errors instead of BaseLLMException.",
            }
        ]
        self.assertFalse(score_eval_case(case_54805, gnani_findings_only_code).passed)
        gnani_with_md = gnani_findings_only_code + [
            {
                "severity": "blocker",
                "path": "README.md",
                "rule": "no_md_files",
                "text": "Remove README.md; contributors should not add or modify .md files.",
            }
        ]
        self.assertTrue(score_eval_case(case_54805, gnani_with_md, cost_usd=0.35).passed)

        cached_cost = estimate_cost_usd(
            "claude-opus-4-6",
            input_tokens=40_000,
            cached_input_tokens=32_000,
            output_tokens=1_200,
        )
        self.assertLess(cached_cost, 1.0)


if __name__ == "__main__":
    unittest.main()
