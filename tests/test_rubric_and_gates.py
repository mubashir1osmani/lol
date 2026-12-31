"""Offline regression tests for the Aria review rubric, new tools, gates, .md house rule, and evals."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core import api
from aria.pr_review import review_agent, triggers
from aria.core.config import Config
from aria.pr_review.difftool import (
    compute_lint_delta,
    extract_call_sites_and_counterparts,
    parse_lint_counts,
)
from aria.pr_review.review_agent import (
    STEP_SAFETY_CEILING,
    SYSTEM_PROMPT,
    AgentResult,
    Completion,
    ReviewContext,
    ToolCall,
    _FINAL_TURN_SUBMIT_NOTICE,
    _run_sdk_session,
    run_agent_loop,
    step_cap,
    tool_find_callers,
    tool_lint_delta,
    tool_repo_rules,
    tool_sibling_layout,
    tool_submit_verdict,
)
from aria.pr_review.review_github import Snapshot
from aria.pr_review.review_planner import plan_pr_risk_map
from aria.pr_review.reviews import (
    SEVERITY_NIT,
    VERDICT_BELOW_STANDARDS,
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
from aria.core.store import Store
from evals.review_evals import (
    EVAL_CASES,
    EVAL_CASES_BY_PR,
    _run_live_case,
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
        # House-rule .md nits no longer flip looks good to needs work.
        self.assertEqual(verdict, VERDICT_LOOKS_GOOD)
        self.assertTrue(ready)
        self.assertFalse(any("AGENTS.md" in b for b in bullets))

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
        # House-rule .md nits are dropped while real code defects are kept.
        self.assertNotIn("AGENTS.md", kept_paths)
        self.assertEqual(kept_paths[0], "litellm/proxy/credential_endpoints/endpoints.py")
        self.assertNotIn("litellm/d.py", kept_paths)
        self.assertEqual(len(res["dropped"]), 1)

    def test_prompt_and_standards_clearly_state_md_house_rule_reason(self) -> None:
        standards_path = Path(__file__).resolve().parent.parent / "review_standards" / "LITELLM_STANDARDS.md"
        standards_text = standards_path.read_text(encoding="utf-8")
        for doc in (SYSTEM_PROMPT, standards_text):
            lower = doc.lower()
            self.assertIn(".md", lower)
            self.assertIn("house-rule", lower)
            self.assertIn("agents.md", lower)
            self.assertIn(".github/", lower)
            self.assertIn("docs", lower)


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
                mock.patch("aria.pr_review.triggers.gather_snapshot", return_value=snap),
                mock.patch("aria.pr_review.triggers.post_issue_comment", side_effect=fake_post),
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
                mock.patch("aria.pr_review.triggers.gather_snapshot", return_value=snap),
                mock.patch("aria.pr_review.triggers.post_issue_comment") as post_mock,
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
                mock.patch("aria.pr_review.review_agent._github_get_with_accept", return_value=gh_payload),
                mock.patch("aria.pr_review.review_agent._raw_file_text", return_value=(endpoints_src, None)),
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

            with mock.patch("aria.pr_review.review_agent._raw_file_text", side_effect=fake_raw):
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

            with mock.patch("aria.pr_review.review_agent._raw_file_text", side_effect=fake_raw_same):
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

            with mock.patch("aria.pr_review.review_agent._raw_file_text", side_effect=fake_raw_worse):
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
                mock.patch("aria.pr_review.review_agent.github_get_json", side_effect=fake_get),
                mock.patch("aria.pr_review.review_agent._raw_file_text", side_effect=fake_raw),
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
                "stars by mask_sensitive_values will be permanently written back to the database as stars. "
                "Recursively restore nested masked fields before writing to Prisma. "
                "This extra trailing sentence pushes the total length well past the maximum word budget so "
                "sentence-boundary trimming must drop it cleanly without cutting mid-sentence."
            )
            findings = [
                {
                    "severity": "blocker",
                    "kind": "defect",
                    "path": "litellm/proxy/credential_endpoints/endpoints.py",
                    "line": 977,
                    "text": too_long,
                    "evidence": {"quote": "for k, v in data.items():"},
                },
                {
                    "severity": "blocker",
                    "kind": "advisory",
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
            self.assertTrue(any("Actions" in r or "approval" in r for r in second.get("status_notes") or ()))
            trimmed_text = ctx.verdict_findings[0]["text"]
            self.assertLessEqual(len(trimmed_text.split()), 40)
            self.assertTrue(trimmed_text.endswith("."))
            self.assertNotIn("...", trimmed_text)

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

    def test_all_seven_eval_cases_have_risk_map_coverage_and_scoring(self) -> None:
        from evals.review_evals import (
            EVAL_JUDGE_MODEL,
            load_lens_eval_spec,
            score_needs_work_cites_changed_line,
        )

        self.assertEqual(len(EVAL_CASES), 7)
        self.assertEqual(
            set(EVAL_CASES_BY_PR.keys()),
            {50744, 54805, 35492, 36837, 38113, 48213, 55901},
        )
        self.assertEqual(EVAL_JUDGE_MODEL, "anthropic/claude-opus-5-5")
        spec = load_lens_eval_spec()
        self.assertEqual(spec["judge_model"], "anthropic/claude-opus-5-5")
        self.assertTrue(any(s["id"] == "needs_work_cites_changed_line" for s in spec["deterministic_scorers"]))
        self.assertTrue(any(c["pr_number"] == 55901 and c["ci_status"] == "failing" for c in spec["cases"]))
        for case in EVAL_CASES:
            ok, details = check_risk_map_coverage(case)
            self.assertTrue(ok, f"PR #{case.pr_number} missing risk checks: {details['missing']}")

        # Red CI + real code bug case: gate-only / zero findings must fail deterministic scorer.
        case_red_ci = EVAL_CASES_BY_PR[55901]
        self.assertTrue(case_red_ci.ci_failing)
        empty_score = score_eval_case(case_red_ci, [], verdict=VERDICT_NEEDS_WORK, cost_usd=0.20)
        self.assertFalse(empty_score.passed)
        self.assertFalse(empty_score.needs_work_cited_changed_line)
        self.assertIn("needs-work must cite at least one changed line", empty_score.notes)
        # Citing a non-changed line also fails.
        bad_line_ok, _ = score_needs_work_cites_changed_line(
            VERDICT_NEEDS_WORK,
            [{"path": "litellm/proxy/auth/auth_checks.py", "line": 999, "text": "wrong line"}],
            changed_files=case_red_ci.changed_files,
        )
        self.assertFalse(bad_line_ok)
        # Citing the actual changed line with the auth bypass bug passes.
        good_red_ci = [
            {
                "severity": "blocker",
                "path": "litellm/proxy/auth/auth_checks.py",
                "line": 123,
                "text": "Returning True on empty/whitespace header_value creates an unauthenticated auth bypass; raise HTTPException(401) instead.",
            }
        ]
        good_red_score = score_eval_case(case_red_ci, good_red_ci, verdict=VERDICT_NEEDS_WORK, cost_usd=0.25)
        self.assertTrue(good_red_score.passed)
        self.assertTrue(good_red_score.needs_work_cited_changed_line)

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
                "line": 2,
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


class LiveEvalAndForcedFinalTurnTests(unittest.TestCase):
    """Regression tests for live eval config wiring, 24-step ceiling, forced final-turn submit, and rubric tuning."""

    def test_live_eval_uses_get_config_and_runs_review_session(self) -> None:
        case = EVAL_CASES_BY_PR[50744]
        fake_result = AgentResult(
            text="needs work",
            verdict=VERDICT_NEEDS_WORK,
            verdict_posted=True,
            ready=False,
            findings=[
                {
                    "severity": "blocker",
                    "path": "litellm/proxy/credential_endpoints/endpoints.py",
                    "line": 977,
                    "text": "update_credential only restores top-level masked values so nested secrets are overwritten with literal '****' on edit.",
                }
            ],
            bullets=["litellm/proxy/credential_endpoints/endpoints.py:977 nested secrets overwritten"],
            cost_usd=0.29,
            cache_read_tokens=18_000,
            cache_creation_tokens=4_000,
            head_sha=case.head_sha,
        )
        seen_repos: list[str] = []

        def fake_session(cfg, _store, number, thread_id, *, mode, post_to_discord):
            seen_repos.append(cfg.github_repository)
            self.assertEqual(number, 50744)
            self.assertEqual(mode, "review")
            self.assertFalse(post_to_discord)
            self.assertTrue(thread_id.startswith("eval-"))
            return fake_result

        with (
            mock.patch("aria.core.config.get_config", return_value=_test_config(github_repository="other/repo")) as get_cfg,
            mock.patch("aria.pr_review.review_agent.run_review_session", side_effect=fake_session),
        ):
            out = _run_live_case(case)

        get_cfg.assert_called_once()
        self.assertEqual(seen_repos, ["BerriAI/litellm"])
        self.assertTrue(out["passed"])
        self.assertTrue(out["under_budget"])
        self.assertEqual(out["cost_usd"], 0.29)

    def test_step_safety_ceiling_is_24(self) -> None:
        self.assertEqual(STEP_SAFETY_CEILING, 24)
        self.assertEqual(step_cap(0), 24)
        self.assertEqual(step_cap(50), 24)
        self.assertEqual(step_cap(10), 10)

    def test_run_agent_loop_forces_submit_verdict_on_final_turn(self) -> None:
        calls: list[dict] = []
        executed: list[tuple[str, dict]] = []

        def fake_complete(model, messages, tools, timeout=1, tool_choice=None):
            turn = len(calls) + 1
            calls.append({
                "turn": turn,
                "tool_names": [t["function"]["name"] for t in tools],
                "tool_choice": tool_choice,
                "last_user": messages[-1]["content"] if messages else "",
            })
            if turn < 3:
                return Completion(None, [ToolCall(f"c{turn}", "get_pr", {})], 10)
            return Completion(
                None,
                [ToolCall("c3", "submit_verdict", {"verdict": VERDICT_NEEDS_WORK, "findings": []})],
                12,
            )

        def fake_execute(name, args):
            executed.append((name, args))
            return json.dumps({"verdict": VERDICT_NEEDS_WORK, "ready": False})

        res = run_agent_loop(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "review"}],
            model="anthropic/claude-opus-4-6",
            complete=fake_complete,
            execute=fake_execute,
            max_steps=3,
            max_tokens=10_000,
            timeout_seconds=30,
        )
        self.assertIsNone(res.exhausted)
        self.assertEqual(res.steps, 3)
        self.assertEqual(calls[0]["tool_choice"], None)
        self.assertGreater(len(calls[0]["tool_names"]), 1)
        self.assertIsNone(calls[2]["tool_choice"])
        self.assertEqual(calls[2]["tool_names"], ["submit_verdict"])
        self.assertEqual(calls[2]["last_user"], _FINAL_TURN_SUBMIT_NOTICE)
        self.assertEqual(executed[-1][0], "submit_verdict")

    def test_sdk_session_forces_submit_on_final_turn_and_recovers_from_max_turns(self) -> None:
        class MaxTurnsExceeded(Exception):
            pass

        class FakeRunHooks:
            pass

        class FakeModelSettings:
            def __init__(self, **kwargs):
                self.kwargs = dict(kwargs)
                self.tool_choice = kwargs.get("tool_choice")

        class FakeAgent:
            def __init__(self, **kwargs):
                self.name = kwargs["name"]
                self.instructions = kwargs["instructions"]
                self.tools = list(kwargs["tools"])
                self.model = kwargs["model"]
                self.model_settings = kwargs["model_settings"]

        def make_sdk(runner_coro):
            def function_tool(fn=None, *, name_override=None, description_override=None, **_kwargs):
                def wrap(func):
                    return SimpleNamespace(name=name_override or func.__name__, fn=func)
                return wrap(fn) if fn is not None else wrap

            return SimpleNamespace(
                Agent=FakeAgent,
                LitellmModel=lambda model: SimpleNamespace(model=model),
                ModelSettings=FakeModelSettings,
                RunHooks=FakeRunHooks,
                RunContextWrapper=object,
                Runner=SimpleNamespace(run=runner_coro),
                function_tool=function_tool,
                set_tracing_disabled=lambda _flag: None,
                MaxTurnsExceeded=MaxTurnsExceeded,
            )

        # Case A: on turn == max_turns, on_llm_start forces submit_verdict and injects notice;
        # submit_verdict posts and even if SDK raises MaxTurnsExceeded entering turn max_turns+1,
        # _run_sdk_session returns cleanly with verdict_posted=True and exhausted=None.
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            cfg = _test_config(review_max_steps=2)
            ctx = ReviewContext(config=cfg, store=store, number=50744, thread_id="1", post_to_discord=False)
            seen_final: dict = {}

            async def run_case_a(agent_obj, run_prompt, *, context, max_turns, hooks):
                input_items = [{"role": "user", "content": run_prompt}]
                await hooks.on_llm_start(None, agent_obj, "", input_items)
                self.assertGreater(len(agent_obj.tools), 1)
                await hooks.on_llm_start(None, agent_obj, "", input_items)
                seen_final["tools"] = [t.name for t in agent_obj.tools]
                seen_final["tool_choice"] = getattr(agent_obj.model_settings, "tool_choice", None)
                seen_final["last_item"] = input_items[-1]
                seen_final["resubmits"] = context.verdict_resubmits
                context.verdict_posted = True
                context.verdict = VERDICT_NEEDS_WORK
                context.verdict_ready = False
                raise MaxTurnsExceeded()

            with (
                mock.patch("aria.pr_review.review_agent._load_sdk", return_value=make_sdk(run_case_a)),
                mock.patch("aria.pr_review.review_agent._prefetch_review_context", return_value=""),
            ):
                res_a = _run_sdk_session(ctx, "review #50744", cfg)

            self.assertIsNone(res_a.exhausted)
            self.assertTrue(res_a.verdict_posted)
            self.assertEqual(res_a.verdict, VERDICT_NEEDS_WORK)
            self.assertEqual(seen_final["tools"], ["submit_verdict"])
            # Opus models use tool_choice="auto" with tools=[submit_verdict] to avoid UnsupportedParamsError.
            self.assertEqual(seen_final["tool_choice"], "auto")
            self.assertEqual(seen_final["last_item"]["content"], _FINAL_TURN_SUBMIT_NOTICE)
            self.assertGreaterEqual(seen_final["resubmits"], 1)

        # Case B: primary run raises MaxTurnsExceeded without posting -> recovery run forces submit_verdict.
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            cfg = _test_config(review_max_steps=3)
            ctx = ReviewContext(config=cfg, store=store, number=36837, thread_id="1", post_to_discord=False)
            run_calls: list[dict] = []

            async def run_case_b(agent_obj, run_prompt, *, context, max_turns, hooks):
                run_calls.append({
                    "max_turns": max_turns,
                    "tools": [t.name for t in agent_obj.tools],
                    "tool_choice": getattr(agent_obj.model_settings, "tool_choice", None),
                    "prompt": run_prompt,
                })
                if len(run_calls) == 1:
                    raise MaxTurnsExceeded()
                context.verdict_posted = True
                context.verdict = VERDICT_NEEDS_WORK
                context.verdict_ready = False
                return SimpleNamespace(final_output="verdict submitted")

            with (
                mock.patch("aria.pr_review.review_agent._load_sdk", return_value=make_sdk(run_case_b)),
                mock.patch("aria.pr_review.review_agent._prefetch_review_context", return_value=""),
            ):
                res_b = _run_sdk_session(ctx, "review #36837", cfg)

            self.assertIsNone(res_b.exhausted)
            self.assertTrue(res_b.verdict_posted)
            self.assertEqual(len(run_calls), 2)
            self.assertEqual(run_calls[1]["max_turns"], 1)
            self.assertEqual(run_calls[1]["tools"], ["submit_verdict"])
            self.assertEqual(run_calls[1]["tool_choice"], "auto")
            self.assertIn(_FINAL_TURN_SUBMIT_NOTICE, run_calls[1]["prompt"])

    def test_rubric_tuning_covers_sdk_without_proxy_bug_and_hot_path_regex_cost(self) -> None:
        standards_path = Path(__file__).resolve().parent.parent / "review_standards" / "LITELLM_STANDARDS.md"
        standards_text = standards_path.read_text(encoding="utf-8")
        for doc in (SYSTEM_PROMPT, standards_text):
            low = doc.lower()
            self.assertIn("llm_router", low)
            self.assertIn("bug", low)
            self.assertIn("regex", low)
            self.assertIn("per-request", low)


class MaintainerToneAndLiveEvalFixesTests(unittest.TestCase):
    """Verify warm maintainer tone and all 4 live-eval fixes from 1228f1b."""

    def test_maintainer_tone_with_md_file_and_two_findings(self) -> None:
        from aria.pr_review.reviews import analyze_pr_files, format_finding_bullet, render_review, resolve_verdict

        gate = assess_gate(
            bots=(),
            head_sha="abc123",
            draft=False,
            merged=False,
            state="open",
            mergeable=True,
            mergeable_state="clean",
            reviews=[],
            comments=[],
            threads=[],
            check_runs=[{"name": "unit", "status": "completed", "conclusion": "success"}],
            combined_state="success",
            workflow_runs=[{"name": "unit", "status": "completed", "conclusion": "success"}],
        )
        files = [
            {"filename": "REVIEW_NOTES.md", "status": "added", "patch": "+# notes\n"},
            {"filename": "litellm/proxy/auth/auth_checks.py", "status": "modified", "patch": "+x = 1\n"},
        ]
        deterministic = analyze_pr_files(files)["deterministic_findings"]
        findings = [
            {
                "severity": "blocker",
                "path": "litellm/proxy/auth/auth_checks.py",
                "line": 142,
                "text": "litellm-dashboard UI_TEAM_ID has no DB row so checking team_table raises TeamNotFoundError and 404s every UI request; exempt UI_TEAM_ID first.",
            },
            {
                "severity": "bug",
                "path": "litellm/integrations/custom_logger.py",
                "line": 88,
                "text": "Calling llm_router.get_model_info() crashes standalone SDK callers when llm_router is None; guard on llm_router before indexing.",
            },
        ]
        verdict, ready, bullets = resolve_verdict(
            gate,
            requested_verdict=VERDICT_NEEDS_WORK,
            findings=findings,
            deterministic_findings=deterministic,
        )
        self.assertEqual(verdict, VERDICT_BELOW_STANDARDS)
        self.assertFalse(ready)
        # format_finding_bullet must omit bracketed severity tags.
        sample_bullet = format_finding_bullet(findings[0])
        self.assertFalse(sample_bullet.startswith("[blocker]"))
        self.assertNotIn("[blocker]", sample_bullet)

        rendered = render_review(verdict, bullets)
        self.assertIn("thank", rendered.lower())
        # .md house-rule nit is dropped from rendered review while real code blockers remain.
        self.assertNotIn("REVIEW_NOTES.md", rendered)
        low = rendered.lower()
        for forbidden in (
            "doesn't meet our standards",
            "needs work",
            "[blocker]",
            "[bug]",
            "[suggestion]",
            "[nit]",
            "rejected",
            "couple things i'd want this pr to do better",
            "happy to take another look once these are in",
            "which seem unnecessary",
        ):
            self.assertNotIn(forbidden, low)
        self.assertNotIn("—", rendered)

    def test_maintainer_tone_md_only_and_clean(self) -> None:
        from aria.pr_review.reviews import contains_banned_stock_phrase, has_genuine_thank_you, render_review

        md_only = render_review(
            VERDICT_NEEDS_WORK,
            ["NOTES.md: contributors should not add or modify .md files in PRs; remove or revert this file."],
        )
        self.assertTrue(has_genuine_thank_you(md_only))
        self.assertIn("NOTES.md", md_only)
        self.assertFalse(contains_banned_stock_phrase(md_only))

        clean = render_review(VERDICT_LOOKS_GOOD, [])
        self.assertTrue(has_genuine_thank_you(clean))
        self.assertIn("look good", clean.lower())
        self.assertFalse(contains_banned_stock_phrase(clean))
        self.assertEqual(len(clean.splitlines()), 1)

    def test_note_finding_and_forced_submit_never_drop_discovered_findings(self) -> None:
        from aria.pr_review.review_agent import (
            _WRAP_UP_NOTICE,
            _build_recovery_prompt,
            _usage_hooks,
            execute_tool,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            cfg = _test_config(review_max_steps=8)
            ctx = ReviewContext(
                config=cfg,
                store=store,
                number=36837,
                thread_id="1",
                post_to_discord=False,
                strict_rubric_verifier=False,
            )
            ctx.snapshot = _make_snapshot()
            ctx.files = []

            noted = json.loads(execute_tool(ctx, "note_finding", {
                "severity": "blocker",
                "kind": "defect",
                "path": "litellm/proxy/auth/auth_checks.py",
                "line": 142,
                "text": "litellm-dashboard UI_TEAM_ID has no team row so lookup raises TeamNotFoundError and 404s every UI request; exempt UI_TEAM_ID.",
            }))
            self.assertTrue(noted["noted"])
            self.assertEqual(noted["count"], 1)

            # Simulate forced final turn where the model erroneously submits looks good with empty findings.
            ctx.forced_final_turn = True
            res = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
            self.assertIn(res["verdict"], (VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS))
            self.assertFalse(res["ready"])
            self.assertTrue(any("TeamNotFoundError" in r for r in res["reasons"]))

            # Verify 75% wrap-up notice fires at turn 6 of 8 in _usage_hooks.
            class FakeRunHooks:
                pass

            sdk = SimpleNamespace(RunHooks=FakeRunHooks, ModelSettings=lambda **kw: SimpleNamespace(**kw))
            ctx2 = ReviewContext(config=cfg, store=store, number=36837, thread_id="1", post_to_discord=False)
            ctx2.noted_findings = list(ctx.noted_findings)
            hooks = _usage_hooks(sdk, ctx2, 0, max_turns=8)
            agent_obj = SimpleNamespace(tools=[SimpleNamespace(name="review_bundle"), SimpleNamespace(name="submit_verdict")], model_settings=SimpleNamespace(tool_choice=None))
            items: list = [{"role": "user", "content": "review #36837"}]
            for _ in range(6):
                asyncio.run(hooks.on_llm_start(None, agent_obj, "", items))
            # The notice rides on the next tool result, never as a new user message.
            self.assertEqual(items, [{"role": "user", "content": "review #36837"}])
            self.assertEqual(ctx2.pending_tool_notice, _WRAP_UP_NOTICE)
            # Recovery prompt includes both noted findings and recent history.
            rec = _build_recovery_prompt("review #36837", ctx2.noted_findings, [{"role": "assistant", "content": "Found TeamNotFoundError on UI_TEAM_ID."}])
            self.assertIn("TeamNotFoundError", rec)
            self.assertIn("Found TeamNotFoundError on UI_TEAM_ID", rec)

    def test_hot_path_regex_scanner_flags_48213_style_per_request_regex(self) -> None:
        from aria.pr_review.reviews import analyze_pr_files, scan_patch_hot_path_regex

        patch = (
            "@@ -10,2 +10,8 @@ def sanitize_body(body: str) -> str:\n"
            "+    pattern = re.compile(r'(?:\\\\.)+|[^\"\\\\]+')\n"
            "+    for match in pattern.finditer(body):\n"
            "+        out.append(match.group(0))\n"
            "+    return re.sub(r'\\x00', '', ''.join(out))\n"
        )
        hits = scan_patch_hot_path_regex("litellm/litellm_core_utils/http_parsing_utils.py", patch)
        self.assertGreaterEqual(len(hits), 2)
        self.assertTrue(any("re.compile" in h["snippet"] for h in hits))
        self.assertTrue(any("re.sub" in h["snippet"] for h in hits))
        self.assertTrue(any(h["high_risk"] for h in hits))

        # Non-hot-path files should not trigger the hot-path regex signal.
        self.assertEqual(scan_patch_hot_path_regex("litellm/scripts/check_docs.py", patch), [])

        signals = analyze_pr_files([
            {"filename": "litellm/litellm_core_utils/http_parsing_utils.py", "status": "modified", "patch": patch},
        ])
        self.assertTrue(signals["hot_path_regex_signals"])

    def test_openai_agents_tracing_disabled_unconditionally_at_startup(self) -> None:
        from aria.core.tracing import configure_litellm_tracing, disable_openai_agents_tracing

        recorded: list[bool] = []
        fake_agents = SimpleNamespace(set_tracing_disabled=lambda flag: recorded.append(bool(flag)))
        with mock.patch.dict(sys.modules, {"agents": fake_agents}, clear=False):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-live-test"}, clear=False):
                self.assertTrue(disable_openai_agents_tracing())
                configure_litellm_tracing(env={})
        self.assertEqual(recorded, [True, True])

    def test_workflow_runs_count_single_source_of_truth_for_50744(self) -> None:
        from aria.pr_review.review_agent import tool_review_bundle
        from aria.pr_review.reviews import summarize_workflow_runs

        # 12 raw workflow runs where "Tests" appears twice -> 11 unique workflows waiting approval.
        raw_runs = [{"name": f"wf-{i}", "status": "action_required", "conclusion": "action_required"} for i in range(10)]
        raw_runs.append({"name": "Tests", "status": "action_required", "conclusion": "action_required"})
        raw_runs.append({"name": "Tests", "status": "action_required", "conclusion": "action_required"})

        wf_info = summarize_workflow_runs(raw_runs)
        self.assertEqual(wf_info["total"], 11)
        self.assertEqual(len(wf_info["action_required"]), 11)

        ci_kind, ci_names = summarize_ci([], "pending", workflow_runs=raw_runs)
        self.assertEqual(ci_kind, "action_required")
        self.assertEqual(len(ci_names), 11)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(config=_test_config(), store=store, number=50744, thread_id="1", post_to_discord=False)
            ctx.snapshot = _make_snapshot(check_runs=[], combined_state="pending", workflow_runs=raw_runs)
            ctx.files = []
            bundle = json.loads(tool_review_bundle(ctx, {}))
        self.assertEqual(bundle["workflow_runs_summary"]["action_required"], 11)
        self.assertEqual(bundle["workflow_runs_summary"]["total"], 11)
        self.assertTrue(any("11 workflow runs" in r for r in bundle["reasons"]))

    def test_sdk_without_router_finding_promoted_from_suggestion_to_bug(self) -> None:
        findings = [
            {
                "severity": "suggestion",
                "path": "litellm/integrations/telemetry.py",
                "line": 42,
                "text": "Accessing llm_router directly breaks standalone SDK callers when llm_router is None; guard on llm_router before lookup.",
            },
            {
                "severity": "suggestion",
                "path": "litellm/integrations/telemetry.py",
                "line": 90,
                "text": "Duplicate helper duplicates existing parser in utils.py; reuse shared helper to avoid drift.",
            },
        ]
        res = verify_findings(findings, strict_word_count=False)
        kept = res["kept"]
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["severity"], "bug")
        self.assertIn("llm_router", kept[0]["text"])
        self.assertEqual(kept[1]["severity"], "suggestion")

    def test_contributor_comment_filters_internal_status_lines_and_omits_actions_approval_promise(self) -> None:
        from aria.pr_review.reviews import render_review

        # Internal status lines and Actions approval never leak into contributor bullets,
        # and Aria never promises "I'll approve the CI workflows so they can run."
        bullets_with_finding = [
            "litellm/proxy/auth/auth_checks.py:142: UI_TEAM_ID has no DB row so team lookup 404s every UI request. I'd exempt UI_TEAM_ID before calling get_team_object.",
            "couldn't read review-thread resolution from github",
            "already merged",
            "github actions awaiting maintainer approval (11 workflow runs action_required: Unit Tests, Lint (+9 more))",
            "cursor[bot] has not reviewed this pr",
        ]
        rendered = render_review(VERDICT_NEEDS_WORK, bullets_with_finding)
        self.assertIn("litellm/proxy/auth/auth_checks.py:142:", rendered)
        low = rendered.lower()
        for leaked in (
            "couldn't read review-thread resolution",
            "already merged",
            "action_required",
            "github actions awaiting maintainer approval",
            "has not reviewed this pr",
            "approve the ci workflows",
        ):
            self.assertNotIn(leaked, low)

    def test_contributor_comment_moves_praise_out_of_do_better_and_uses_warm_approval_when_no_findings(self) -> None:
        from aria.pr_review.reviews import render_review

        # Praise ("The root-cause fix looks right to me.") never goes into a "do better" list,
        # and when no actionable findings remain on looks good, uses the warm approval form.
        rendered_praise_only = render_review(
            VERDICT_LOOKS_GOOD,
            [
                "The root-cause fix looks right to me.",
                "couldn't read review-thread resolution from github",
                "already merged",
            ],
        )
        self.assertIn("thank", rendered_praise_only.lower())
        self.assertIn("The root-cause fix looks right to me.", rendered_praise_only)
        self.assertNotIn("do better", rendered_praise_only.lower())
        self.assertNotIn("\n- ", rendered_praise_only)
        self.assertNotIn("already merged", rendered_praise_only.lower())

        # On needs work with Actions approval only and no findings: NEVER render approval wording
        # ("Everything looks good on my end") and NEVER promise to approve CI workflows.
        rendered_actions_only = render_review(
            VERDICT_NEEDS_WORK,
            [
                "I found no code defects in this change.",
                "github actions awaiting maintainer approval (11 workflow runs action_required: Tests)",
            ],
        )
        self.assertIn("thank", rendered_actions_only.lower())
        self.assertNotIn("everything looks good", rendered_actions_only.lower())
        self.assertNotIn("looks good", rendered_actions_only.lower())
        self.assertNotIn("didn't spot any code issues", rendered_actions_only.lower())
        self.assertNotIn("approve the ci workflows", rendered_actions_only.lower())
        self.assertNotIn("do better", rendered_actions_only.lower())
        self.assertNotIn("found no code defects", rendered_actions_only.lower())
        self.assertNotIn("action_required", rendered_actions_only.lower())

        # With praise + a real finding: praise goes right after thank-you, ONLY the real finding is a bullet.
        rendered_praise_plus_finding = render_review(
            VERDICT_NEEDS_WORK,
            [
                "The root-cause fix looks right to me.",
                "litellm/integrations/telemetry.py:42: Accessing llm_router directly breaks standalone SDK callers when llm_router is None. I'd guard on llm_router before calling it.",
            ],
        )
        self.assertIn("thank", rendered_praise_plus_finding.lower())
        self.assertIn("The root-cause fix looks right to me.", rendered_praise_plus_finding)
        self.assertNotIn("do better", rendered_praise_plus_finding.lower())
        bullet_lines = [ln for ln in rendered_praise_plus_finding.splitlines() if ln.startswith("- ")]
        self.assertEqual(len(bullet_lines), 1)
        self.assertIn("litellm/integrations/telemetry.py:42:", bullet_lines[0])

    def test_contributor_comment_never_truncates_bullets_mid_sentence(self) -> None:
        from aria.pr_review.reviews import _truncate_words, clean_review_text, render_review

        # Rule 4: Long multi-sentence text trims at a sentence boundary with no "..." and no dangling fragment.
        long_text = (
            "litellm/proxy/auth/auth_checks.py:142: Checking the team table unconditionally breaks dashboard "
            "requests because UI_TEAM_ID ('litellm-dashboard') has no row in LiteLLM_TeamTable and raises "
            "TeamNotFoundError. I'd exempt UI_TEAM_ID before calling get_team_object so UI requests keep working. "
            "This extra third sentence is intentionally verbose to push past a tight character limit so that "
            "clean_review_text must trim cleanly at the previous sentence boundary instead of slicing mid-word."
        )
        trimmed = clean_review_text(long_text, limit=295)
        self.assertNotIn("...", trimmed)
        self.assertTrue(trimmed.endswith("."))
        self.assertIn("so UI requests keep working.", trimmed)

        # _truncate_words trims at sentence boundary rather than chopping mid-phrase like "I'd skip this check without".
        wordy = (
            "This regex runs on every proxy request body and allocates heavily on escape-heavy JSON strings. "
            "I'd skip this check without a cheap byte pre-check or only run it when orjson raises JSONDecodeError. "
            "Adding a third trailing sentence ensures the word count exceeds forty words and triggers sentence trimming "
            "cleanly right after the second complete sentence without cutting off mid-clause."
        )
        word_trimmed = _truncate_words(wordy, max_words=40)
        self.assertNotIn("...", word_trimmed)
        self.assertTrue(word_trimmed.endswith("."))
        self.assertIn("when orjson raises JSONDecodeError.", word_trimmed)

        rendered = render_review(VERDICT_NEEDS_WORK, [long_text])
        self.assertNotIn("...", rendered)
        bullet_lines = [ln for ln in rendered.splitlines() if ln.startswith("- ")]
        self.assertEqual(len(bullet_lines), 1)
        self.assertTrue(bullet_lines[0].endswith("."))

    def test_team_auth_signal_surfaces_sentinel_team_ids_for_36837(self) -> None:
        from aria.pr_review.reviews import analyze_pr_files, scan_patch_team_auth_signals

        patch = (
            "@@ -110,4 +110,8 @@ async def _check_team(team_id: str, prisma_client):\n"
            "+    team_obj = await get_team_object(team_id=team_id, prisma_client=prisma_client)\n"
            "+    if team_obj is None:\n"
            "+        raise TeamNotFoundError(team_id)\n"
        )
        hits = scan_patch_team_auth_signals("litellm/proxy/auth/auth_checks.py", patch)
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("UI_TEAM_ID ('litellm-dashboard')", hits[0]["sentinel_team_ids"])
        self.assertIn("LiteLLM_TeamTable", hits[0]["note"])
        self.assertIn("note_finding", hits[0]["note"])

        signals = analyze_pr_files([
            {"filename": "litellm/proxy/auth/auth_checks.py", "status": "modified", "patch": patch},
        ])
        self.assertTrue(signals["team_auth_signals"])

        # Non-auth, non-team files do not trigger.
        self.assertEqual(
            scan_patch_team_auth_signals("litellm/llms/openai/chat/transformation.py", "@@ -1,1 +1,2 @@\n+x = 1\n"),
            [],
        )

    def test_hot_path_regex_signal_demands_concrete_worst_case_analysis_for_48213(self) -> None:
        from aria.pr_review.reviews import scan_patch_hot_path_regex

        patch = (
            "@@ -161,4 +162,8 @@ def _has_int_outside_orjson_range(body: bytes) -> bool:\n"
            "+    for m in _INT_SCAN_RE.finditer(body):\n"
            "+        if len(m.group(0)) >= 19:\n"
            "+            return True\n"
        )
        hits = scan_patch_hot_path_regex("litellm/proxy/common_utils/http_parsing_utils.py", patch)
        self.assertEqual(len(hits), 1)
        combined = f"{hits[0]['note']} {hits[0]['required_analysis']}".lower()
        self.assertIn("input size", combined)
        self.assertIn("per-request", combined)
        self.assertIn("backtracking", combined)
        self.assertIn("escape-heavy", combined)
        self.assertIn("note_finding", combined)

    def test_reviewer_notes_and_tool_failure_caveats_stay_maintainer_only_and_clean_pr_gets_warm_approval(self) -> None:
        from aria.pr_review.reviews import render_review

        # Case 1: Clean PR (#55001) where the ONLY items submitted are reviewer_notes (tagged by kind and/or tool error).
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(
                config=_test_config(review_bot_logins=()),
                store=store,
                number=55001,
                thread_id="1",
                post_to_discord=False,
                strict_rubric_verifier=False,
            )
            ctx.snapshot = _make_snapshot(
                check_runs=[{"name": "unit", "status": "completed", "conclusion": "success"}],
                combined_state="success",
                workflow_runs=[{"name": "unit", "status": "completed", "conclusion": "success"}],
            )
            ctx.files = []
            res = json.loads(tool_submit_verdict(ctx, {
                "verdict": VERDICT_NEEDS_WORK,
                "findings": [
                    {
                        "kind": "reviewer_note",
                        "path": "",
                        "text": "I couldn't search the backend health-check code because search_code errored.",
                    },
                    {
                        "severity": "suggestion",
                        "kind": "reviewer_note",
                        "path": "litellm/proxy/health_endpoints.py",
                        "line": 10,
                        "text": "I couldn't run search_code (the tool errored) to verify all callers.",
                    },
                ],
                "reviewer_notes": ["File diff was truncated at 4500 chars."],
                "summary": "I couldn't run search_code on the health-check module.",
            }))

        self.assertEqual(res["verdict"], VERDICT_LOOKS_GOOD)
        self.assertTrue(res["ready"])
        self.assertEqual(ctx.verdict_findings, [])
        self.assertGreaterEqual(len(ctx.verdict_reviewer_notes), 3)
        rendered = render_review(ctx.verdict, ctx.verdict_bullets, praise=ctx.verdict_praise)
        self.assertIn("thank", rendered.lower())
        self.assertIn("look good", rendered.lower())
        self.assertNotIn("everything looks good on my end", rendered.lower())
        self.assertNotIn("search_code", rendered)
        self.assertNotIn("couldn't", rendered.lower())
        self.assertNotIn("do better", rendered.lower())

        # Case 2: PR with a real defect AND a tool-failure reviewer_note -> only the defect appears to contributor.
        ver = verify_findings([
            {
                "severity": "blocker",
                "path": "litellm/proxy/auth/auth_checks.py",
                "line": 142,
                "text": "UI_TEAM_ID has no DB row so lookup raises TeamNotFoundError. I'd exempt UI_TEAM_ID first.",
            },
            {
                "kind": "reviewer_note",
                "path": "litellm/proxy/auth/auth_checks.py",
                "line": 1,
                "text": "I couldn't run search_code (the tool errored) to verify secondary endpoints.",
            },
            {
                "severity": "suggestion",
                "path": "general",
                "text": "Unanchored observation without a concrete file path.",
            },
        ])
        self.assertEqual(len(ver["kept"]), 1)
        self.assertEqual(ver["kept"][0]["path"], "litellm/proxy/auth/auth_checks.py")
        self.assertEqual(len(ver["reviewer_notes"]), 2)

    def test_praise_lead_in_stripped_from_defect_and_summary_used_only_for_one_line_praise(self) -> None:
        from aria.pr_review.reviews import render_review

        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.json")
            ctx = ReviewContext(
                config=_test_config(),
                store=store,
                number=50744,
                thread_id="1",
                post_to_discord=False,
                strict_rubric_verifier=False,
            )
            ctx.snapshot = _make_snapshot()
            ctx.files = []
            res = json.loads(tool_submit_verdict(ctx, {
                "verdict": VERDICT_NEEDS_WORK,
                "findings": [
                    {
                        "severity": "blocker",
                        "kind": "defect",
                        "path": "litellm/proxy/credential_endpoints/endpoints.py",
                        "line": 977,
                        "text": "The Reco change looks fine: update_credential still overwrites nested masked secrets with literal stars. I'd recursively restore nested fields before saving.",
                    },
                ],
                "summary": "The Reco cleanup looks solid. Extra second sentence should not appear.",
            }))

        self.assertEqual(res["verdict"], VERDICT_BELOW_STANDARDS)
        rendered = render_review(ctx.verdict, ctx.verdict_bullets, praise=ctx.verdict_praise)
        self.assertIn("thank", rendered.lower())
        self.assertIn("The Reco cleanup looks solid.", rendered)
        self.assertNotIn("do better", rendered.lower())
        self.assertNotIn("Extra second sentence", rendered)
        bullet_lines = [ln for ln in rendered.splitlines() if ln.startswith("- ")]
        self.assertEqual(len(bullet_lines), 1)
        self.assertNotIn("The Reco change looks fine", bullet_lines[0])
        self.assertIn("update_credential still overwrites nested masked secrets", bullet_lines[0])

    def test_sdk_router_signal_flags_38113_non_proxy_llm_router_access(self) -> None:
        from aria.pr_review.reviews import analyze_pr_files, scan_patch_sdk_router_signals

        patch = (
            "@@ -338,4 +340,9 @@ async def async_pre_call_deployment_hook(\n"
            "+        if self.search_tool_name:\n"
            "+            from litellm.proxy.proxy_server import llm_router\n"
            "+            self._select_search_tool_from_router(llm_router=llm_router)\n"
        )
        hits = scan_patch_sdk_router_signals("litellm/integrations/websearch_interception/handler.py", patch)
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("llm_router is None", hits[0]["note"])
        self.assertIn("note_finding", hits[0]["note"])

        signals = analyze_pr_files([
            {"filename": "litellm/integrations/websearch_interception/handler.py", "status": "modified", "patch": patch},
        ])
        self.assertTrue(signals["sdk_router_signals"])

        # Proxy-only files under litellm/proxy/ should not trigger the standalone-SDK signal.
        self.assertEqual(
            scan_patch_sdk_router_signals("litellm/proxy/proxy_server.py", patch),
            [],
        )

    def test_48213_synthetic_orjson_prescan_patch_surfaces_perf_candidates_and_skips_module_precompile(self) -> None:
        from aria.pr_review.reviews import analyze_pr_files, scan_patch_hot_path_regex

        patch = (
            "@@ -155,6 +155,19 @@ import orjson\n"
            "+_FLOAT_ROUNDING_RE = re.compile(rb'(?:\\d+\\.\\d{15,}|\\d+[eE][+-]?\\d+)')\n"
            "+\n"
            "+def _needs_stdlib_json(body: bytes) -> bool:\n"
            "+    return bool(_FLOAT_ROUNDING_RE.search(body))\n"
            "+\n"
            "+def parse_response_body(body: bytes) -> dict:\n"
            "+    if _needs_stdlib_json(body):\n"
            "+        return json.loads(body)\n"
            "+    return orjson.loads(body)\n"
        )
        path = "litellm/proxy/common_utils/http_parsing_utils.py"
        hits = scan_patch_hot_path_regex(path, patch)
        self.assertGreaterEqual(len(hits), 2)
        # Module-level precompiled regex definition itself is not flagged.
        self.assertFalse(any("_FLOAT_ROUNDING_RE = re.compile" in h["snippet"] for h in hits))
        # Per-request regex scan and JSON re-parse ARE surfaced as performance defect candidates.
        regex_hits = [h for h in hits if h["kind"] == "regex_scan"]
        json_hits = [h for h in hits if h["kind"] == "json_reparse"]
        self.assertEqual(len(regex_hits), 1)
        self.assertEqual(regex_hits[0]["function"], "_needs_stdlib_json")
        self.assertTrue(regex_hits[0]["high_risk"])
        self.assertGreaterEqual(len(json_hits), 1)
        combined = f"{regex_hits[0]['note']} {regex_hits[0]['required_analysis']}".lower()
        self.assertIn("performance defect candidate", combined)
        self.assertIn("cheap", combined)
        self.assertIn("linear", combined)
        self.assertIn("off the hot path", combined)

        files = [{"filename": path, "status": "modified", "patch": patch}]
        signals = analyze_pr_files(files)
        self.assertTrue(signals["hot_path_regex_signals"])
        risk = deterministic_risk_map("fix(proxy): avoid orjson float rounding", files)
        self.assertIn("hot_path", risk["checks_required"])

    def test_hot_path_scanner_covers_streaming_callbacks_and_core_utils_full_body_scans(self) -> None:
        from aria.pr_review.reviews import scan_patch_hot_path_regex

        streaming_patch = (
            "@@ -200,3 +200,8 @@ def chunk_parser(self, chunk: bytes) -> dict:\n"
            "+    decoded = chunk.decode('utf-8')\n"
            "+    for i in range(len(decoded)):\n"
            "+        if decoded[i] == '.':\n"
            "+            return json.loads(decoded)\n"
        )
        stream_hits = scan_patch_hot_path_regex("litellm/litellm_core_utils/streaming_handler.py", streaming_patch)
        kinds = {h["kind"] for h in stream_hits}
        self.assertIn("full_body_scan", kinds)
        self.assertIn("json_reparse", kinds)

        callback_patch = (
            "@@ -90,2 +90,6 @@ async def async_log_success_event(self, payload: dict):\n"
            "+    raw = json.dumps(payload)\n"
            "+    return _REDACT_RE.sub('[redacted]', raw)\n"
        )
        cb_hits = scan_patch_hot_path_regex("litellm/integrations/datadog/datadog.py", callback_patch)
        self.assertEqual({h["kind"] for h in cb_hits}, {"json_reparse", "regex_scan"})

        proxy_handler_patch = (
            "@@ -40,2 +40,6 @@ async def chat_completion(request: Request):\n"
            "+    body = await request.body()\n"
            "+    if _SCAN_RE.search(body):\n"
            "+        return json.loads(body)\n"
        )
        proxy_hits = scan_patch_hot_path_regex("litellm/proxy/chat_endpoints.py", proxy_handler_patch)
        self.assertEqual({h["kind"] for h in proxy_hits}, {"regex_scan", "json_reparse"})

    def test_hot_path_scanner_skips_module_precompiled_regex_used_only_at_startup(self) -> None:
        from aria.pr_review.reviews import scan_patch_hot_path_regex

        startup_patch = (
            "@@ -1,2 +1,18 @@\n"
            "+_CONFIG_KEY_RE = re.compile(r'^[a-z0-9_.-]+$')\n"
            "+_DEFAULT_MATCH = _CONFIG_KEY_RE.match('default_key')\n"
            "+\n"
            "+async def on_startup(app):\n"
            "+    for route in app.routes:\n"
            "+        if _CONFIG_KEY_RE.match(route.name):\n"
            "+            register_route(route)\n"
            "+\n"
            "+def load_proxy_config(raw: dict) -> dict:\n"
            "+    return {k: v for k, v in raw.items() if _CONFIG_KEY_RE.match(k)}\n"
            "+\n"
            "+class ProxyConfigLoader:\n"
            "+    _CLASS_RE = re.compile(r'^v\\d+$')\n"
            "+\n"
            "+    def __init__(self, version: str):\n"
            "+        self.ok = bool(self._CLASS_RE.match(version))\n"
        )
        self.assertEqual(scan_patch_hot_path_regex("litellm/proxy/proxy_server.py", startup_patch), [])
        self.assertEqual(
            scan_patch_hot_path_regex("litellm/litellm_core_utils/http_parsing_utils.py", startup_patch),
            [],
        )

    def test_standards_and_prompt_require_justifying_cheap_linear_hot_path_claims(self) -> None:
        from aria.pr_review.reviews import render_review

        standards_path = Path(__file__).resolve().parent.parent / "review_standards" / "LITELLM_STANDARDS.md"
        standards_text = standards_path.read_text(encoding="utf-8")
        for doc in (SYSTEM_PROMPT, standards_text):
            low = doc.lower()
            self.assertIn("cheap", low)
            self.assertIn("linear", low)
            self.assertIn("off the hot path", low)
            self.assertIn("precompiled", low)
            self.assertIn("one-time", low)
        rendered = render_review(
            VERDICT_BELOW_STANDARDS,
            ["litellm/proxy/common_utils/http_parsing_utils.py:162: regex scan runs on every response body; only fall back on parse error."],
        )
        self.assertIn("thank", rendered.lower())


if __name__ == "__main__":
    unittest.main()
