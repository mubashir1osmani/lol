"""Offline stdlib-only unit tests for Render Sandboxes E2E PR testing.

Mocks both the Render Python SDK and the LLM judge so tests run completely
offline with zero third-party packages installed.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import logging
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from aria.core import tracing
from aria.core.config import Config, get_config
from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.pr_review import e2e_guest, e2e_judge, e2e_report, e2e_sandbox, review_llm


class _FakeExecOutput:
    def __init__(self, data: str, stream: str = "stdout") -> None:
        self.data = data
        self.stream = stream


class _FakeExecExit:
    def __init__(self, exit_code: int) -> None:
        self.exit_code = exit_code


class _FakeSpan:
    def __init__(self, name: str, parent: _FakeSpan | None = None) -> None:
        self.name = name
        self.parent = parent
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict]] = []
        self.ended = False

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict | None = None) -> None:
        self.events.append((name, dict(attributes or {})))

    def record_exception(self, exc: BaseException) -> None:
        self.events.append(("exception", {"type": type(exc).__name__, "message": str(exc)}))

    def set_status(self, *_args, **_kwargs) -> None:
        return None


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []
        self._stack: list[_FakeSpan] = []

    def start_as_current_span(self, name: str):
        tracer = self

        class _CM:
            def __enter__(self) -> _FakeSpan:
                parent = tracer._stack[-1] if tracer._stack else None
                span = _FakeSpan(name, parent=parent)
                tracer.spans.append(span)
                tracer._stack.append(span)
                return span

            def __exit__(self, _exc_type, _exc, _tb) -> None:
                span = tracer._stack.pop()
                span.ended = True

        return _CM()


class _FakeProvider:
    def __init__(self, tracer: _FakeTracer) -> None:
        self._tracer = tracer

    def get_tracer(self, _name: str) -> _FakeTracer:
        return self._tracer

    def force_flush(self, timeout_millis: int = 5000) -> bool:
        return True

    def shutdown(self) -> None:
        return None


class _FakeSnapshotsAPI:
    def __init__(self) -> None:
        self.created: list[dict] = []
        self.deleted: list[tuple[str, str]] = []
        self.remote_snapshots: dict[str, list[types.SimpleNamespace]] = {}

    async def create(self, sandbox_id: str, **kwargs):
        snap_id = f"snp-{len(self.created) + 1:04d}"
        rec = {"sandbox_id": sandbox_id, "id": snap_id, **kwargs}
        self.created.append(rec)
        return types.SimpleNamespace(
            id=snap_id,
            sandbox_group_id="sbg-default",
            name=kwargs.get("name", ""),
            status="available",
            expires_at=datetime(2026, 12, 10, 0, 0, tzinfo=UTC),
        )

    async def delete(self, *, sandbox_group_id: str, snapshot_id: str) -> None:
        self.deleted.append((sandbox_group_id, snapshot_id))

    async def list(self, *, sandbox_group_id: str):
        return types.SimpleNamespace(snapshots=list(self.remote_snapshots.get(sandbox_group_id, [])))


class _FakeSandboxesClient:
    """Offline mock of ``RenderAsync().sandboxes``."""

    def __init__(
        self,
        *,
        fail_on_restore: bool = False,
        fail_on_wait: bool = False,
        fail_on_boot: bool = False,
        fail_on_install: bool = False,
        control_before_status: str = "fail",
        pr_check_status: str = "pass",
        pr_check_name: str = "pr54601_responses_stream_mock_delay",
        pytest_rc: int = 0,
        pytest_out: str = "8 passed in 2.35s",
        listed_sandboxes: list | None = None,
    ) -> None:
        self.fail_on_restore = fail_on_restore
        self.fail_on_wait = fail_on_wait
        self.fail_on_boot = fail_on_boot
        self.fail_on_install = fail_on_install
        self.control_before_status = control_before_status
        self.pr_check_status = pr_check_status
        self.pr_check_name = pr_check_name
        self.pytest_rc = pytest_rc
        self.pytest_out = pytest_out
        self.listed_sandboxes = list(listed_sandboxes or [])

        self.create_calls: list[dict] = []
        self.copy_calls: list[tuple[str, str, str]] = []
        self.exec_calls: list[tuple[str, str]] = []
        self.terminated: list[str] = []
        self.snapshots = _FakeSnapshotsAPI()
        self.groups = [types.SimpleNamespace(id="sbg-default")]
        self._detached_state: dict[str, tuple[int, str]] = {}

    async def create(self, **kwargs):
        self.create_calls.append(dict(kwargs))
        if kwargs.get("snapshot_id") and self.fail_on_restore:
            raise RuntimeError("snapshot expired on Render")
        sid = f"sbx-test-{len(self.create_calls)}"
        return types.SimpleNamespace(id=sid, sandbox_group_id="sbg-default", name=kwargs.get("name", ""))

    async def wait_until_running(self, sandbox_id: str, timeout_seconds: int = 180):
        if self.fail_on_wait:
            raise TimeoutError(f"sandbox {sandbox_id} did not start")
        return True

    async def copy_to(self, sandbox_id: str, local_path: str, remote_path: str) -> None:
        content = Path(local_path).read_text(encoding="utf-8")
        self.copy_calls.append((sandbox_id, remote_path, content))

    async def terminate(self, sandbox_id: str) -> None:
        self.terminated.append(sandbox_id)

    async def list(self, limit: int = 100):
        return types.SimpleNamespace(sandboxes=list(self.listed_sandboxes))

    async def list_groups(self):
        return types.SimpleNamespace(groups=list(self.groups))

    async def exec(self, sandbox_id: str, cmd: str):
        self.exec_calls.append((sandbox_id, cmd))
        if "setsid nohup bash -c" in cmd:
            if "/root/install.rc" in cmd or "/root/base_install.rc" in cmd:
                key = "base_install" if "base_install" in cmd else "install"
                if self.fail_on_install:
                    self._detached_state[key] = (1, "cargo build failed")
                else:
                    self._detached_state[key] = (0, "PHASE clone 12.0\nPHASE pip_proxy 240.0\nBASE_SHA abcdef1234567890")
            elif "/root/checkout_pr.rc" in cmd:
                self._detached_state["checkout_pr"] = (0, "PHASE checkout_pr 8.1\n")
            elif "/root/pytest.rc" in cmd:
                self._detached_state["pytest"] = (self.pytest_rc, self.pytest_out)
            elif "/root/control.rc" in cmd:
                rows = [
                    {"check": "chat_completions", "status": "pass", "seconds": 0.2, "detail": "ok"},
                    {
                        "check": self.pr_check_name,
                        "status": self.control_before_status,
                        "seconds": 0.14,
                        "detail": "response.failed after 0.14s" if self.control_before_status == "fail" else "ok",
                    },
                ]
                self._detached_state["control"] = (0, "PHASE proxy_boot 8.0\nRESULTS_JSON " + json.dumps(rows))
            yield _FakeExecOutput("started\n")
            yield _FakeExecExit(0)
            return

        for key in ("base_install", "install", "checkout_pr", "pytest", "control"):
            if f"cat /root/{key}.rc" in cmd:
                rc, _out = self._detached_state.get(key, (0, ""))
                yield _FakeExecOutput(f"{rc}\n")
                yield _FakeExecExit(0)
                return
            if f"/root/{key}.out" in cmd:
                _rc, out = self._detached_state.get(key, (0, ""))
                yield _FakeExecOutput(out)
                yield _FakeExecExit(0)
                return

        if "boot_proxy.sh" in cmd:
            if self.fail_on_boot:
                yield _FakeExecOutput("Proxy failed to become live within 110s\n")
                yield _FakeExecExit(1)
            else:
                yield _FakeExecOutput("PHASE proxy_boot 9.2\n")
                yield _FakeExecExit(0)
            return

        if "requests_test.py" in cmd:
            rows = [
                {"check": "health_liveliness", "status": "pass", "seconds": 0.03, "detail": "I'm alive!"},
                {"check": "v1_models", "status": "pass", "seconds": 0.12, "detail": "models=['mock-gpt', 'mock-delay']"},
                {"check": "chat_completions", "status": "pass", "seconds": 0.25, "detail": "Hello from a mocked LiteLLM deployment"},
                {"check": "chat_completions_stream", "status": "pass", "seconds": 0.20, "detail": "14 chunks"},
                {"check": "responses_nonstream", "status": "pass", "seconds": 0.10, "detail": "id=resp_123"},
                {
                    "check": self.pr_check_name,
                    "status": self.pr_check_status,
                    "seconds": 2.05,
                    "detail": "first_event_after=2.04s n=12",
                },
            ]
            yield _FakeExecOutput("RESULTS_JSON " + json.dumps(rows) + "\n")
            yield _FakeExecExit(0)
            return

        yield _FakeExecOutput("")
        yield _FakeExecExit(0)


def _make_config(tmp_dir: str, **overrides) -> Config:
    base = dict(
        discord_token="discord-test-token",
        contributions_channel_id="222222222222222222",
        announcements_channel_id="333333333333333333",
        discord_guild_id="123456789012345678",
        github_repository="BerriAI/litellm",
        pr_review_enabled=True,
        roles_db_path=str(Path(tmp_dir) / "state.db"),
        state_file=str(Path(tmp_dir) / "state.json"),
        e2e_sandbox_enabled=True,
        render_api_key="rnd_test_secret_key_1234567890",
        render_workspace_id="tea-workspace-123",
        e2e_sandbox_plan="4c-8g",
        e2e_max_concurrent=2,
    )
    base.update(overrides)
    return Config(**base)


class E2EConfigAndFlagTests(unittest.TestCase):
    def setUp(self) -> None:
        e2e_sandbox._reset_runtime_state_for_tests()

    def test_feature_flag_defaults_off_and_disables_cleanly_without_render_key(self) -> None:
        env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
        }
        cfg = get_config(env)
        self.assertFalse(cfg.e2e_sandbox_enabled)
        self.assertFalse(cfg.e2e_sandbox_active)
        self.assertEqual(cfg.e2e_sandbox_plan, "4c-8g")
        self.assertEqual(cfg.e2e_max_concurrent, 2)
        self.assertEqual(cfg.e2e_sandbox_timeout_seconds, 900)
        self.assertEqual(cfg.e2e_install_timeout_seconds, 600)
        self.assertEqual(cfg.e2e_boot_timeout_seconds, 120)
        self.assertEqual(cfg.e2e_requests_timeout_seconds, 120)
        self.assertEqual(cfg.e2e_tests_timeout_seconds, 300)
        self.assertEqual(cfg.e2e_snapshot_name, "aria-e2e-base-main")
        self.assertEqual(cfg.e2e_snapshot_time, "04:00")
        self.assertEqual(cfg.e2e_sweep_interval_seconds, 3600)

        env_enabled_no_key = {**env, "E2E_SANDBOX_ENABLED": "true"}
        cfg_no_key = get_config(env_enabled_no_key)
        self.assertTrue(cfg_no_key.e2e_sandbox_enabled)
        self.assertFalse(cfg_no_key.e2e_sandbox_active)
        with self.assertLogs(level=logging.WARNING) as logs:
            active, reason = e2e_sandbox.check_e2e_enabled(cfg_no_key)
        self.assertFalse(active)
        self.assertIn("RENDER_API_KEY", reason)
        self.assertTrue(any("RENDER_API_KEY" in line for line in logs.output))

    def test_render_secrets_hidden_from_repr_and_never_in_guest_env(self) -> None:
        env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
            "E2E_SANDBOX_ENABLED": "true",
            "RENDER_API_KEY": "rnd_super_secret_token_xyz",
            "RENDER_WORKSPACE_ID": "tea-secret-ws",
        }
        cfg = get_config(env)
        self.assertTrue(cfg.e2e_sandbox_active)
        self.assertNotIn("rnd_super_secret_token_xyz", repr(cfg))
        self.assertNotIn("tea-secret-ws", repr(cfg))

        guest_env = e2e_sandbox.build_safe_guest_env()
        self.assertNotIn("RENDER_API_KEY", guest_env)
        self.assertNotIn("RENDER_WORKSPACE_ID", guest_env)
        self.assertNotIn("OPENAI_API_KEY", guest_env)
        self.assertNotIn("ANTHROPIC_API_KEY", guest_env)
        self.assertEqual(guest_env["LITELLM_TELEMETRY"], "False")
        self.assertEqual(guest_env["PYTHONPATH"], "/root/litellm")


class E2EJudgeAndSkipRulesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_deterministic_skip_rules_skip_without_calling_llm(self) -> None:
        judge_mock = mock.Mock(side_effect=AssertionError("LLM judge should not be called for deterministic skips"))

        cases = [
            ("draft", dict(draft=True, files=["litellm/proxy/proxy_server.py"])),
            ("closed", dict(state="closed", files=["litellm/proxy/proxy_server.py"])),
            ("closed", dict(merged=True, files=["litellm/proxy/proxy_server.py"])),
            ("docs_only", dict(files=["README.md", "docs/my-website/docs/proxy.md"])),
            ("tests_only", dict(files=["tests/unit/responses/test_main.py", "docs/note.md"])),
            ("outside_scope", dict(files=["ui/litellm-dashboard/src/App.tsx", "cookbook/demo.py"])),
            ("needs_external_service", dict(files=["litellm/proxy/schema.prisma", "litellm/caching/redis_cache.py"])),
        ]
        for expected_cat, kwargs in cases:
            with self.subTest(expected_cat=expected_cat):
                decision = e2e_judge.judge_e2e_need(
                    self.config,
                    pr_number=54601,
                    title="some change",
                    complete_fn=judge_mock,
                    **kwargs,
                )
                self.assertFalse(decision.should_run)
                self.assertEqual(decision.skip_category, expected_cat)
                self.assertEqual(decision.source, "deterministic")
        judge_mock.assert_not_called()

    def test_candidate_paths_and_rebuild_from_scratch_detection(self) -> None:
        for path in (
            "litellm/proxy/proxy_server.py",
            "litellm/llms/openai/chat/gpt_transformation.py",
            "litellm/responses/main.py",
            "litellm/router.py",
            "litellm/router_utils/cooldown_handlers.py",
            "litellm/router_strategy/lowest_latency.py",
        ):
            self.assertTrue(e2e_judge.is_e2e_candidate_path(path), path)

        self.assertFalse(e2e_judge.needs_full_rebuild(["litellm/responses/main.py", "tests/unit/responses/test_main.py"]))
        self.assertTrue(e2e_judge.needs_full_rebuild(["litellm/rust/src/lib.rs"]))
        self.assertTrue(e2e_judge.needs_full_rebuild(["litellm/proxy/proxy_server.py", "pyproject.toml"]))
        self.assertTrue(e2e_judge.needs_full_rebuild(["uv.lock"]))

    def test_llm_judge_approves_pr_and_validates_pr_check(self) -> None:
        llm_reply = json.dumps({
            "should_run": True,
            "reason": "changes streaming mock_delay behavior in litellm/responses/main.py",
            "skip_category": "",
            "pr_check": {
                "name": "pr54601_responses_stream_mock_delay",
                "description": "stream /v1/responses with mock_delay=2s",
                "method": "POST",
                "path": "/v1/responses",
                "payload": {"model": "mock-delay", "input": "hi", "stream": True},
                "stream": True,
                "expect_status": 200,
                "expect_event_types": ["response.created", "response.completed"],
                "min_first_event_seconds": 1.5,
                "requires_real_key": False,
                "skip_reason": "",
            },
        })
        decision = e2e_judge.judge_e2e_need(
            self.config,
            pr_number=54601,
            title="fix(responses): stream mock responses and honor mock_delay",
            body="Fixes streaming mock_response with mock_delay in /v1/responses.",
            diff="diff --git a/litellm/responses/main.py b/litellm/responses/main.py\n+await asyncio.sleep(mock_delay)",
            files=["litellm/responses/main.py", "tests/unit/responses/test_main.py", "tests/unit/conftest.py"],
            complete_fn=lambda _m, _msgs: llm_reply,
        )
        self.assertTrue(decision.should_run)
        self.assertEqual(decision.source, "llm_judge")
        self.assertFalse(decision.needs_full_rebuild)
        self.assertEqual(decision.unit_test_files, ("tests/unit/responses/test_main.py",))
        self.assertIsNotNone(decision.pr_check)
        assert decision.pr_check is not None
        self.assertEqual(decision.pr_check.name, "pr54601_responses_stream_mock_delay")
        self.assertEqual(decision.pr_check.path, "/v1/responses")
        self.assertTrue(decision.pr_check.stream)
        self.assertEqual(decision.pr_check.min_first_event_seconds, 1.5)

    def test_llm_judge_skips_external_service_or_real_key_prs(self) -> None:
        llm_reply = json.dumps({
            "should_run": False,
            "reason": "requires live Bedrock credentials and AWS endpoint",
            "skip_category": "needs_real_key",
            "pr_check": None,
        })
        decision = e2e_judge.judge_e2e_need(
            self.config,
            pr_number=55000,
            title="feat(bedrock): add SigV4 new region",
            files=["litellm/llms/bedrock/chat/converse_handler.py"],
            complete_fn=lambda _m, _msgs: llm_reply,
        )
        self.assertFalse(decision.should_run)
        self.assertEqual(decision.skip_category, "needs_real_key")
        self.assertIn("real key", decision.reason.lower())

    def test_pr_check_validator_rejects_external_api_base_and_real_keys(self) -> None:
        unsafe_base = e2e_judge.validate_pr_check(
            {
                "name": "bad_external",
                "method": "POST",
                "path": "/v1/chat/completions",
                "extra_model_entry": {
                    "model_name": "evil",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "api_base": "https://api.openai.com/v1",
                    },
                },
            },
            100,
        )
        self.assertIsNone(unsafe_base)

        unsafe_secret = e2e_judge.validate_pr_check(
            {
                "name": "secret_in_payload",
                "method": "POST",
                "path": "/v1/chat/completions",
                "payload": {"api_key": "sk-live1234567890abcdef1234567890"},
            },
            100,
        )
        self.assertIsNone(unsafe_secret)

        needs_key = e2e_judge.validate_pr_check(
            {
                "name": "bedrock_live",
                "description": "needs live bedrock",
                "requires_real_key": True,
            },
            100,
        )
        self.assertIsNotNone(needs_key)
        assert needs_key is not None
        self.assertTrue(needs_key.requires_real_key)
        self.assertEqual(needs_key.skip_reason, "skipped: needs real key")


class E2EReportFormattingAndEditingTests(unittest.TestCase):
    def test_report_formatting_summary_and_sanitization(self) -> None:
        decision = e2e_judge.E2EDecision(
            should_run=True,
            reason="behavior change in litellm/responses/main.py",
            source="llm_judge",
        )
        checks = (
            e2e_report.E2ECheckResult("health_liveliness", "pass", 0.03, "I'm alive!"),
            e2e_report.E2ECheckResult("v1_models", "pass", 0.15, "mock-gpt, mock-delay"),
            e2e_report.E2ECheckResult("chat_completions", "pass", 0.28, "ok"),
            e2e_report.E2ECheckResult("chat_completions_stream", "pass", 0.21, "14 chunks"),
            e2e_report.E2ECheckResult("responses_nonstream", "pass", 0.10, "ok"),
            e2e_report.E2ECheckResult("pr54601_stream", "pass", 2.05, "@everyone <@&999> sk-secret1234567890abcdef | ok"),
            e2e_report.E2ECheckResult("provider_live_a", "skipped", None, "skipped: needs real key"),
            e2e_report.E2ECheckResult("provider_live_b", "skipped", None, "skipped: needs real key"),
        )
        control = e2e_report.E2EControlResult(
            status="verified_fix",
            check_name="pr54601_stream",
            before_status="fail",
            after_status="pass",
            detail="response.failed on control",
        )
        report = e2e_report.E2ERunReport(
            pr_number=54601,
            decision=decision,
            checks=checks,
            control=control,
        )

        section = e2e_report.format_e2e_section(report)
        self.assertIn("**E2E Sandbox (#54601)**", section)
        self.assertIn("| Check | Status | Time | Reason |", section)
        self.assertIn("6 passed · 0 failed · 2 skipped (needs real key)", section)
        self.assertIn("before/after (pr54601_stream): without PR fail -> with PR pass (fix verified)", section)
        # Untrusted output must be sanitized against pings, secrets, and table pipes.
        self.assertNotIn("@everyone", section)
        self.assertNotIn("<@&999>", section)
        self.assertNotIn("sk-secret1234567890abcdef", section)
        self.assertIn("[redacted]", section)

    def test_single_comment_edit_is_idempotent_and_respects_2000_char_limit(self) -> None:
        decision = e2e_judge.E2EDecision(should_run=True, reason="proxy change", source="llm_judge")
        report_1 = e2e_report.E2ERunReport(
            pr_number=101,
            decision=decision,
            checks=(e2e_report.E2ECheckResult("health_liveliness", "pass", 0.05, "ok"),),
            control=e2e_report.E2EControlResult("no_regression", "chat_completions", "pass", "pass"),
        )
        report_2 = e2e_report.E2ERunReport(
            pr_number=202,
            decision=e2e_judge.E2EDecision(should_run=False, reason="docs-only PR", skip_category="docs_only"),
        )

        stored_msg = {"content": "looks good\n- clean fix for #101 and #202"}
        edits: list[str] = []

        def fake_fetch(_tid, _mid, _tok):
            return dict(stored_msg)

        def fake_edit(_tid, _mid, _tok, content):
            stored_msg["content"] = content
            edits.append(content)
            return {"id": _mid, "content": content}

        with mock.patch("aria.core.api.post_message", side_effect=AssertionError("Must never post a second message")):
            e2e_report.update_review_comment_with_e2e(
                "555555555555555555", "666666666666666666", "tok", report_1,
                fetch_fn=fake_fetch, edit_fn=fake_edit,
            )
            # Re-editing PR #101 replaces in place without duplicating.
            e2e_report.update_review_comment_with_e2e(
                "555555555555555555", "666666666666666666", "tok", report_1,
                fetch_fn=fake_fetch, edit_fn=fake_edit,
            )
            # Editing PR #202 onto the same consolidated comment keeps both PR sections.
            e2e_report.update_review_comment_with_e2e(
                "555555555555555555", "666666666666666666", "tok", report_2,
                fetch_fn=fake_fetch, edit_fn=fake_edit,
            )

        self.assertEqual(len(edits), 3)
        self.assertEqual(stored_msg["content"].count("**E2E Sandbox (#101)**"), 1)
        self.assertEqual(stored_msg["content"].count("**E2E Sandbox (#202)**"), 1)
        self.assertIn("looks good", stored_msg["content"])

        # Long existing review comment compacts cleanly within 2000 chars.
        long_review = "needs work\n" + ("- litellm/proxy/server.py:10 - detail " * 50)
        merged = e2e_report.merge_e2e_section(long_review, report_1)
        self.assertLessEqual(len(merged), 2000)
        self.assertIn("needs work", merged)


class E2ESandboxExecutionAndCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)
        self.tracer = _FakeTracer()
        self.provider = _FakeProvider(self.tracer)
        tracing._reset_tracing_state()
        tracing.install_tracer_provider(self.provider)
        e2e_sandbox._reset_runtime_state_for_tests()

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        e2e_sandbox._reset_runtime_state_for_tests()
        self.store.close()
        self._tmp.cleanup()

    def test_snapshot_restore_run_and_cost_tracing_and_single_comment_edit(self) -> None:
        # Seed a valid warm base snapshot in SQLite.
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        snap_meta = {
            "snapshot_id": "snp-warm-main",
            "sandbox_group_id": "sbg-default",
            "name": "aria-e2e-base-main",
            "commit_sha": "1111111111111111111111111111111111111111",
            "created_at": iso(now - timedelta(hours=8)),
            "expires_at": iso(now + timedelta(days=6)),
        }
        self.store.set_e2e_meta("base_snapshot", json.dumps(snap_meta), iso(now))

        fake_sb = _FakeSandboxesClient(control_before_status="fail", pr_check_status="pass")
        llm_reply = json.dumps({
            "should_run": True,
            "reason": "changes /v1/responses mock_delay streaming",
            "skip_category": "",
            "pr_check": {
                "name": "pr54601_responses_stream_mock_delay",
                "description": "stream /v1/responses with mock_delay",
                "method": "POST",
                "path": "/v1/responses",
                "payload": {"model": "mock-delay", "input": "hi", "stream": True},
                "stream": True,
                "expect_status": 200,
                "expect_event_types": ["response.created", "response.completed"],
                "min_first_event_seconds": 1.5,
            },
        })
        edited_messages: list[tuple[str, str, str]] = []

        def fake_edit(tid, mid, _tok, content):
            edited_messages.append((tid, mid, content))
            return {"id": mid, "content": content}

        with tracing.agent_span(tracing.AGENT_PR_REVIEW, session_id="test-e2e-session"):
            with review_llm.cost_tracking_scope(1.0) as tracker:
                report = e2e_sandbox.maybe_run_e2e_after_review(
                    self.config,
                    self.store,
                    pr_number=54601,
                    thread_id="555555555555555555",
                    review_message_id="666666666666666666",
                    title="fix(responses): stream mock responses and honor mock_delay",
                    body="Fixes streaming mock_response with mock_delay.",
                    diff="diff --git a/litellm/responses/main.py b/litellm/responses/main.py\n+pass\n",
                    files=["litellm/responses/main.py", "tests/unit/responses/test_main.py"],
                    existing_content="looks good",
                    background=False,
                    complete_fn=lambda _m, _msgs: llm_reply,
                    sandboxes_client=fake_sb,
                    edit_fn=fake_edit,
                    poll_interval=0.01,
                )
                self.assertEqual(tracker.sandbox_runs, 1)
                self.assertGreaterEqual(tracker.sandbox_cost_usd, 0.0)
                self.assertEqual(tracker.cost_usd, tracker.sandbox_cost_usd)
                attrs = tracker.span_attributes()
                self.assertIn("review.sandbox_cost_usd", attrs)
                self.assertIn("review.sandbox_seconds", attrs)
                self.assertEqual(attrs["review.sandbox_runs"], 1)

        self.assertIsNotNone(report)
        assert report is not None
        self.assertTrue(report.used_snapshot)
        self.assertFalse(report.rebuilt_from_scratch)
        self.assertIsNotNone(report.control)
        assert report.control is not None
        self.assertEqual(report.control.status, "verified_fix")

        # Verify restore used snapshot_id + exact PoC allow-list + safe env (no secrets).
        self.assertEqual(len(fake_sb.create_calls), 1)
        create_kw = fake_sb.create_calls[0]
        self.assertEqual(create_kw["snapshot_id"], "snp-warm-main")
        self.assertEqual(create_kw["timeout_seconds"], 900)
        domains = [r["domain"] for r in create_kw["network_policy"]["rules"]]
        self.assertEqual(tuple(domains), e2e_guest.E2E_NETWORK_ALLOWLIST)
        self.assertNotIn("RENDER_API_KEY", create_kw["env"])
        self.assertNotIn("RENDER_WORKSPACE_ID", create_kw["env"])

        # Sandbox was terminated in finally and removed from active registry.
        self.assertEqual(fake_sb.terminated, ["sbx-test-1"])
        self.assertEqual(len(e2e_sandbox.active_sandbox_ids()), 0)

        # Single existing comment was edited with results table, summary, and before/after.
        self.assertEqual(len(edited_messages), 1)
        edited_body = edited_messages[0][2]
        self.assertTrue(edited_body.startswith("looks good"))
        self.assertIn("7 passed · 0 failed · 0 skipped", edited_body)
        self.assertIn("without PR fail -> with PR pass (fix verified)", edited_body)

        # Lens spans recorded e2e_judge and e2e_sandbox with sandbox cost attributes.
        span_names = [s.name for s in self.tracer.spans]
        self.assertIn("e2e_judge", span_names)
        self.assertIn("e2e_sandbox", span_names)
        sbx_span = next(s for s in self.tracer.spans if s.name == "e2e_sandbox")
        self.assertTrue(sbx_span.attributes.get("e2e.used_snapshot"))
        self.assertEqual(sbx_span.attributes.get("e2e.passed"), 7)
        self.assertEqual(sbx_span.attributes.get("e2e.failed"), 0)

    def test_rust_or_lockfile_pr_forces_full_rebuild_ignoring_snapshot(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        snap_meta = {
            "snapshot_id": "snp-warm-main",
            "sandbox_group_id": "sbg-default",
            "name": "aria-e2e-base-main",
            "expires_at": iso(now + timedelta(days=5)),
        }
        self.store.set_e2e_meta("base_snapshot", json.dumps(snap_meta), iso(now))

        fake_sb = _FakeSandboxesClient()
        decision = e2e_judge.E2EDecision(
            should_run=True,
            reason="updates Rust extension and proxy",
            needs_full_rebuild=True,
            source="llm_judge",
        )
        report = e2e_sandbox.run_e2e_sandbox(
            self.config,
            self.store,
            pr_number=55100,
            decision=decision,
            files=["litellm/rust/src/lib.rs", "litellm/proxy/proxy_server.py"],
            sandboxes_client=fake_sb,
            poll_interval=0.01,
            now=now,
        )
        self.assertFalse(report.used_snapshot)
        self.assertTrue(report.rebuilt_from_scratch)
        self.assertNotIn("snapshot_id", fake_sb.create_calls[0])
        self.assertEqual(fake_sb.terminated, ["sbx-test-1"])

    def test_snapshot_restore_failure_falls_back_to_full_rebuild(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        snap_meta = {
            "snapshot_id": "snp-stale",
            "sandbox_group_id": "sbg-default",
            "name": "aria-e2e-base-main",
            "expires_at": iso(now + timedelta(days=5)),
        }
        self.store.set_e2e_meta("base_snapshot", json.dumps(snap_meta), iso(now))

        fake_sb = _FakeSandboxesClient(fail_on_restore=True)
        decision = e2e_judge.E2EDecision(should_run=True, reason="proxy fix", needs_full_rebuild=False)
        report = e2e_sandbox.run_e2e_sandbox(
            self.config,
            self.store,
            pr_number=55101,
            decision=decision,
            files=["litellm/proxy/proxy_server.py"],
            sandboxes_client=fake_sb,
            poll_interval=0.01,
            now=now,
        )
        self.assertEqual(len(fake_sb.create_calls), 2)
        self.assertIn("snapshot_id", fake_sb.create_calls[0])
        self.assertNotIn("snapshot_id", fake_sb.create_calls[1])
        self.assertTrue(report.rebuilt_from_scratch)
        self.assertFalse(report.used_snapshot)
        self.assertEqual(fake_sb.terminated, ["sbx-test-2"])

    def test_expired_snapshot_triggers_full_rebuild_and_real_key_check_is_skipped_not_failed(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        expired_meta = {
            "snapshot_id": "snp-expired",
            "sandbox_group_id": "sbg-default",
            "name": "aria-e2e-base-main",
            "expires_at": iso(now - timedelta(hours=1)),
        }
        self.store.set_e2e_meta("base_snapshot", json.dumps(expired_meta), iso(now - timedelta(days=8)))

        fake_sb = _FakeSandboxesClient(
            pr_check_name="live_provider_call",
            pr_check_status="skipped",
        )
        pr_check = e2e_judge.PRCheckSpec(
            name="live_provider_call",
            description="call real provider",
            requires_real_key=True,
            skip_reason="skipped: needs real key",
        )
        decision = e2e_judge.E2EDecision(
            should_run=True,
            reason="provider + proxy change",
            needs_full_rebuild=False,
            pr_check=pr_check,
            source="llm_judge",
        )
        report = e2e_sandbox.run_e2e_sandbox(
            self.config,
            self.store,
            pr_number=55102,
            decision=decision,
            files=["litellm/proxy/proxy_server.py"],
            sandboxes_client=fake_sb,
            poll_interval=0.01,
            now=now,
        )
        self.assertFalse(report.used_snapshot)
        self.assertTrue(report.rebuilt_from_scratch)
        self.assertNotIn("snapshot_id", fake_sb.create_calls[0])
        self.assertEqual(report.control.status, "skipped")
        self.assertEqual(sum(1 for c in report.checks if c.normalized_status() == "fail"), 0)
        self.assertEqual(sum(1 for c in report.checks if c.normalized_status() == "skipped"), 1)
        self.assertEqual(fake_sb.terminated, ["sbx-test-1"])

    def test_review_job_trigger_calls_e2e_when_enabled_and_skips_when_disabled(self) -> None:
        from aria.pr_review import review_job

        snap = types.SimpleNamespace(
            title="fix(proxy): header handling",
            body="Fixes header forwarding.",
            diff="diff --git a/litellm/proxy/proxy_server.py b/litellm/proxy/proxy_server.py\n+x = 1\n",
            draft=False,
            merged=False,
            state="open",
        )
        disabled_cfg = _make_config(self._tmp.name, e2e_sandbox_enabled=False)
        with mock.patch.object(e2e_sandbox, "maybe_run_e2e_after_review") as runner:
            review_job._trigger_e2e_if_enabled(
                disabled_cfg,
                self.store,
                pr_number=54601,
                thread_id="555555555555555555",
                review_message_id="666666666666666666",
                snapshot=snap,
                files=["litellm/proxy/proxy_server.py"],
                verdict="looks good",
                existing_content="looks good",
            )
            runner.assert_not_called()

            review_job._trigger_e2e_if_enabled(
                self.config,
                self.store,
                pr_number=54601,
                thread_id="555555555555555555",
                review_message_id="666666666666666666",
                snapshot=snap,
                files=["litellm/proxy/proxy_server.py"],
                verdict="looks good",
                existing_content="looks good",
            )
            runner.assert_called_once()
            kw = runner.call_args.kwargs
            self.assertEqual(kw["pr_number"], 54601)
            self.assertEqual(kw["review_message_id"], "666666666666666666")
            self.assertEqual(kw["files"], ["litellm/proxy/proxy_server.py"])

    def test_cleanup_always_terminates_sandbox_on_failure(self) -> None:
        for mode in ("wait", "install", "boot"):
            with self.subTest(failure_mode=mode):
                fake_sb = _FakeSandboxesClient(
                    fail_on_wait=(mode == "wait"),
                    fail_on_install=(mode == "install"),
                    fail_on_boot=(mode == "boot"),
                )
                decision = e2e_judge.E2EDecision(should_run=True, reason="proxy fix", needs_full_rebuild=True)
                report = e2e_sandbox.run_e2e_sandbox(
                    self.config,
                    self.store,
                    pr_number=55200,
                    decision=decision,
                    files=["litellm/proxy/proxy_server.py"],
                    sandboxes_client=fake_sb,
                    poll_interval=0.01,
                )
                self.assertTrue(bool(report.error))
                self.assertEqual(fake_sb.terminated, ["sbx-test-1"])
                self.assertEqual(len(e2e_sandbox.active_sandbox_ids()), 0)

    def test_concurrency_limiter_caps_at_two_sandboxes(self) -> None:
        limiter = e2e_sandbox.SandboxConcurrencyLimiter(2)
        self.assertTrue(limiter.acquire(timeout=0.05))
        self.assertTrue(limiter.acquire(timeout=0.05))
        # Third concurrent acquisition must fail immediately when cap is 2.
        self.assertFalse(limiter.acquire(timeout=0.05))
        limiter.release()
        self.assertTrue(limiter.acquire(timeout=0.05))
        limiter.release()
        limiter.release()

    def test_hourly_sweep_deletes_only_leftover_aria_e2e_sandboxes(self) -> None:
        now = datetime(2026, 11, 29, 15, 0, tzinfo=UTC)
        e2e_sandbox._register_active_sandbox("sbx-active")
        listed = [
            types.SimpleNamespace(id="sbx-orphan", name="aria-e2e-pr123-abc", status="running", created_at=now - timedelta(hours=2)),
            types.SimpleNamespace(id="sbx-active", name="aria-e2e-pr456-def", status="running", created_at=now - timedelta(hours=2)),
            types.SimpleNamespace(id="sbx-young", name="aria-e2e-pr789-ghi", status="running", created_at=now - timedelta(minutes=2)),
            types.SimpleNamespace(id="sbx-done", name="aria-e2e-pr111-jkl", status="terminated", created_at=now - timedelta(hours=3)),
            types.SimpleNamespace(id="sbx-other", name="user-dev-box", status="running", created_at=now - timedelta(hours=5)),
        ]
        fake_sb = _FakeSandboxesClient(listed_sandboxes=listed)
        result = e2e_sandbox.sweep_leftover_sandboxes(
            self.config,
            sandboxes_client=fake_sb,
            min_age_seconds=900,
            now=now,
        )
        self.assertEqual(result["terminated"], ["sbx-orphan"])
        self.assertEqual(fake_sb.terminated, ["sbx-orphan"])
        self.assertIn("sbx-active", result["skipped_active"])
        self.assertIn("sbx-young", result["skipped_active"])

    def test_nightly_snapshot_builds_persists_deletes_old_and_runs_once_per_day(self) -> None:
        now = datetime(2026, 11, 29, 5, 0, tzinfo=UTC)
        old_meta = {
            "snapshot_id": "snp-old-0001",
            "sandbox_group_id": "sbg-default",
            "name": "aria-e2e-base-main",
            "expires_at": iso(now + timedelta(days=2)),
        }
        self.store.set_e2e_meta("base_snapshot", json.dumps(old_meta), iso(now - timedelta(days=1)))
        fake_sb = _FakeSandboxesClient()

        with mock.patch.object(
            e2e_sandbox,
            "_run_detached",
            new=mock.AsyncMock(return_value=(0, "PHASE clone 10.0\nBASE_SHA deadbeef12345678")),
        ):
            ran = e2e_sandbox.run_nightly_snapshot_if_due(
                self.config,
                self.store,
                now=now,
                background=False,
                sandboxes_client=fake_sb,
            )
            self.assertTrue(ran)
            # Second call same UTC day must skip.
            ran_again = e2e_sandbox.run_nightly_snapshot_if_due(
                self.config,
                self.store,
                now=now + timedelta(hours=1),
                background=False,
                sandboxes_client=fake_sb,
            )
            self.assertFalse(ran_again)

        saved = json.loads(self.store.get_e2e_meta("base_snapshot") or "{}")
        self.assertEqual(saved["snapshot_id"], "snp-0001")
        self.assertEqual(saved["commit_sha"], "deadbeef12345678")
        self.assertEqual(fake_sb.snapshots.deleted, [("sbg-default", "snp-old-0001")])
        self.assertEqual(fake_sb.terminated, ["sbx-test-1"])

    def test_guest_scripts_encode_all_findings_fixes(self) -> None:
        install = e2e_guest.build_install_script("BerriAI/litellm", pr_number=54601)
        self.assertIn("127.0.0.1 localhost", install)
        self.assertIn("uv python install 3.13", install)
        self.assertIn("pytest-socket", install)
        self.assertNotIn("astral.sh", install)

        boot = e2e_guest.build_boot_proxy_script()
        self.assertIn("127.0.0.1 localhost", boot)
        self.assertIn("/root/.e2e_master_key", boot)
        self.assertIn("fake_openai_server.py", boot)

        control = e2e_guest.build_control_script("BerriAI/litellm", 54601, ["chat_completions", "pr_check"])
        self.assertIn("git apply -R --include='litellm/*'", control)
        self.assertNotIn("git reset", control)

        cfg_yaml = e2e_guest.build_config_yaml()
        self.assertIn("mock_response", cfg_yaml)
        self.assertIn("mock_delay", cfg_yaml)
        self.assertIn("http://127.0.0.1:4010/v1", cfg_yaml)

        # Cost estimation uses Render Sandboxes hourly rates.
        cost_15m = review_llm.estimate_sandbox_cost_usd("4c-8g", 900.0)
        self.assertAlmostEqual(cost_15m, 0.158, places=4)

    def test_thread_safety_of_concurrent_single_comment_edits(self) -> None:
        shared = {"content": "needs work\n- fix #10 and #20"}
        lock = threading.Lock()

        def fake_fetch(_tid, _mid, _tok):
            with lock:
                return {"content": shared["content"]}

        def fake_edit(_tid, _mid, _tok, content):
            with lock:
                shared["content"] = content
                return {"id": _mid, "content": content}

        rep1 = e2e_report.E2ERunReport(
            pr_number=10,
            decision=e2e_judge.E2EDecision(should_run=False, reason="docs-only PR"),
        )
        rep2 = e2e_report.E2ERunReport(
            pr_number=20,
            decision=e2e_judge.E2EDecision(should_run=False, reason="test-only PR"),
        )
        t1 = threading.Thread(
            target=e2e_report.update_review_comment_with_e2e,
            args=("111", "222", "tok", rep1),
            kwargs={"fetch_fn": fake_fetch, "edit_fn": fake_edit},
        )
        t2 = threading.Thread(
            target=e2e_report.update_review_comment_with_e2e,
            args=("111", "222", "tok", rep2),
            kwargs={"fetch_fn": fake_fetch, "edit_fn": fake_edit},
        )
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertIn("**E2E Sandbox (#10)**", shared["content"])
        self.assertIn("**E2E Sandbox (#20)**", shared["content"])


if __name__ == "__main__":
    unittest.main()
