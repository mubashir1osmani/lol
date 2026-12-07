"""Offline stdlib-only tests for Aria's support repro sandbox & mocks."""

from __future__ import annotations

import json
import os
import threading
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock

from aria.core.config import Config
from aria.core.tracing import _reset_tracing_state
from aria.pr_review.review_llm import cost_tracking_scope, parse_responses_output
from aria.support import support_agent
from tests.test_three_agents import _install_in_memory_exporter, _span_attrs
from aria.support.repro_mocks import (
    SupportMockServer,
    gemini_openai_call_id_mock_config,
    validate_mock_config,
)
from aria.support.repro_sandbox import (
    REPRO_NETWORK_ALLOWLIST,
    ReproConcurrencyLimiter,
    ReproRequest,
    ReproResult,
    build_scrubbed_env,
    extract_reported_litellm_version,
    resolve_repro_backend,
    run_repro_in_subprocess,
    run_support_repro,
    sanitize_litellm_version,
    should_offer_repro,
    validate_repro_script,
)


def _make_config(**overrides) -> Config:
    base = {
        "discord_token": "secret-discord-token",
        "discord_public_key": "",
        "discord_guild_id": "123",
        "contributions_channel_id": "456",
        "announcements_channel_id": "789",
        "github_repository": "BerriAI/litellm",
        "support_repro_enabled": True,
        "support_repro_backend": "subprocess",
        "support_repro_timeout_seconds": 30,
        "support_repro_max_runs": 2,
        "support_repro_memory_mb": 256,
        "support_max_cost_usd": 0.25,
        "review_model": "anthropic/claude-sonnet-5-5",
        "fast_model": "anthropic/claude-haiku-4-5",
    }
    base.update(overrides)
    return Config(**base)


def _fake_responses_tool_call(call_id: str, name: str, arguments: dict, response_id: str = "resp_1"):
    return parse_responses_output(
        {
            "id": response_id,
            "output": [
                {
                    "type": "function_call",
                    "id": f"fc_{call_id}",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments),
                }
            ],
            "usage": {"input_tokens": 120, "output_tokens": 45},
        }
    )


# Shared repro & fix scripts for the real-world Gemini 503 -> OpenAI 259-char call_id bug.
GEMINI_OPENAI_REPRO_SCRIPT = r'''
import json
import os
import sys
import urllib.error
import urllib.request

gemini_base = os.environ["MOCK_GEMINI_API_BASE"]
openai_base = os.environ["MOCK_OPENAI_API_BASE"]


def post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-mock-only"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# Turn 1: Gemini 3 returns a tool call with a ~259-char call_id (packed thought_signature).
status1, turn1 = post_json(
    f"{gemini_base}/v1/chat/completions",
    {"model": "gemini/gemini-3.1-flash-lite", "messages": [{"role": "user", "content": "check weather"}]},
)
assert status1 == 200, f"expected 200 on turn 1, got {status1}"
long_call_id = turn1["choices"][0]["message"]["tool_calls"][0]["id"]
assert len(long_call_id) == 259, f"expected 259-char call_id, got {len(long_call_id)}"

# Build multi-turn conversation history where input[5] carries the long Gemini call_id.
history = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "how are you"},
    {"role": "assistant", "content": "doing well"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": long_call_id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": long_call_id, "content": '{"temp_f": 72}'},
]

# Turn 2: Primary Gemini router deployment fails with 503 high demand.
status2, err2 = post_json(
    f"{gemini_base}/v1/chat/completions",
    {"model": "gemini/gemini-3.1-flash-lite", "messages": history},
)
assert status2 == 503, f"expected 503 fallback trigger from Gemini, got {status2}"

# Router falls back to OpenAI gpt-6-luna with the unmodified history -> fails with 400.
status3, err3 = post_json(
    f"{openai_base}/responses",
    {"model": "gpt-6-luna", "input": history},
)
if status3 != 200:
    msg = (err3.get("error") or {}).get("message") or str(err3)
    print(f"OpenAI fallback rejected request ({status3}): {msg}", file=sys.stderr)
    sys.exit(1)
print("unexpectedly succeeded")
'''

GEMINI_OPENAI_FIX_SCRIPT = r'''
import copy
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

gemini_base = os.environ["MOCK_GEMINI_API_BASE"]
openai_base = os.environ["MOCK_OPENAI_API_BASE"]


class CallIdShortenerHook:
    """CustomLogger / pre-call hook rewriting oversized tool call IDs consistently with a reversible map."""

    def __init__(self, max_len=64):
        self.max_len = max_len
        self.orig_to_short = {}
        self.short_to_orig = {}

    def shorten(self, call_id):
        if not isinstance(call_id, str) or len(call_id) <= self.max_len:
            return call_id
        if call_id not in self.orig_to_short:
            digest = hashlib.sha256(call_id.encode("utf-8")).hexdigest()[:24]
            short_id = f"call_{digest}"
            self.orig_to_short[call_id] = short_id
            self.short_to_orig[short_id] = call_id
        return self.orig_to_short[call_id]

    def restore(self, short_id):
        return self.short_to_orig.get(short_id, short_id)

    def rewrite_messages(self, messages):
        rewritten = copy.deepcopy(messages)
        for item in rewritten:
            if not isinstance(item, dict):
                continue
            for tc in item.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    tc["id"] = self.shorten(tc["id"])
            for field in ("tool_call_id", "call_id"):
                if isinstance(item.get(field), str):
                    item[field] = self.shorten(item[field])
        return rewritten


def post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-mock-only"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


status1, turn1 = post_json(
    f"{gemini_base}/v1/chat/completions",
    {"model": "gemini/gemini-3.1-flash-lite", "messages": [{"role": "user", "content": "check weather"}]},
)
assert status1 == 200
long_call_id = turn1["choices"][0]["message"]["tool_calls"][0]["id"]
assert len(long_call_id) == 259

history = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "check weather"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": long_call_id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": long_call_id, "content": '{"temp_f": 72}'},
]

# Trigger the same 503 from Gemini.
status2, _ = post_json(
    f"{gemini_base}/v1/chat/completions",
    {"model": "gemini/gemini-3.1-flash-lite", "messages": history},
)
assert status2 == 503

# Apply candidate pre-call hook before falling back to OpenAI.
hook = CallIdShortenerHook(max_len=64)
fixed_history = hook.rewrite_messages(history)
short_id = fixed_history[4]["tool_calls"][0]["id"]
assert len(short_id) <= 64
assert fixed_history[5]["tool_call_id"] == short_id
assert hook.restore(short_id) == long_call_id

status3, ok3 = post_json(
    f"{openai_base}/responses",
    {"model": "gpt-6-luna", "input": fixed_history},
)
if status3 != 200:
    print(f"Fix failed ({status3}): {ok3}", file=sys.stderr)
    sys.exit(1)
print(f"Fix verified: shortened {len(long_call_id)} -> {len(short_id)} chars, OpenAI returned 200")
'''

GEMINI_OPENAI_BROKEN_FIX_SCRIPT = r'''
import copy
import json
import os
import sys
import urllib.error
import urllib.request

gemini_base = os.environ["MOCK_GEMINI_API_BASE"]
openai_base = os.environ["MOCK_OPENAI_API_BASE"]


def post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-mock-only"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


status1, turn1 = post_json(
    f"{gemini_base}/v1/chat/completions",
    {"model": "gemini/gemini-3.1-flash-lite", "messages": [{"role": "user", "content": "check weather"}]},
)
long_call_id = turn1["choices"][0]["message"]["tool_calls"][0]["id"]
history = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "check weather"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": long_call_id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": long_call_id, "content": '{"temp_f": 72}'},
]
# Broken fix: assigns mismatched IDs to assistant tool_calls vs tool message!
broken = copy.deepcopy(history)
broken[4]["tool_calls"][0]["id"] = "call_aaa111"
broken[5]["tool_call_id"] = "call_bbb222"

status3, err3 = post_json(
    f"{openai_base}/responses",
    {"model": "gpt-6-luna", "input": broken},
)
if status3 != 200:
    print(f"Broken fix rejected ({status3}): {err3}", file=sys.stderr)
    sys.exit(1)
'''


class SupportMockServerTests(unittest.TestCase):
    def test_validate_mock_config_and_gemini_openai_preset(self) -> None:
        preset = gemini_openai_call_id_mock_config(
            gemini_call_id_len=259,
            max_call_id_len=64,
            gemini_first_call_returns_tool_call=True,
        )
        validated = validate_mock_config(preset)
        self.assertEqual(len(validated["routes"]), 2)

        with SupportMockServer(validated) as server:
            # Health endpoint works.
            with urllib.request.urlopen(f"{server.base_url}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

            # Call 1 to Gemini returns 200 with 259-char call_id.
            req1 = urllib.request.Request(
                f"{server.base_url}/gemini/v1/chat/completions",
                data=json.dumps({"model": "gemini/gemini-3.1-flash-lite", "messages": []}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req1, timeout=5) as resp:
                body1 = json.loads(resp.read().decode("utf-8"))
                call_id = body1["choices"][0]["message"]["tool_calls"][0]["id"]
                self.assertEqual(len(call_id), 259)

            # Call 2 to Gemini returns 503 high demand.
            req2 = urllib.request.Request(
                f"{server.base_url}/gemini/v1/chat/completions",
                data=json.dumps({"model": "gemini/gemini-3.1-flash-lite", "messages": []}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req2, timeout=5)
            self.assertEqual(ctx.exception.code, 503)

            # OpenAI rejects 259-char call_id with exact length error message.
            payload = {
                "model": "gpt-6-luna",
                "input": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function"}]},
                    {"role": "tool", "tool_call_id": call_id, "content": "ok"},
                ],
            }
            req3 = urllib.request.Request(
                f"{server.base_url}/openai/v1/responses",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx3:
                urllib.request.urlopen(req3, timeout=5)
            self.assertEqual(ctx3.exception.code, 400)
            err_body = json.loads(ctx3.exception.read().decode("utf-8"))
            self.assertIn("string too long", err_body["error"]["message"])
            self.assertIn("maximum length 64", err_body["error"]["message"])
            self.assertIn("length 259", err_body["error"]["message"])

            # Reset clears request history and route call sequence counters.
            reset_req = urllib.request.Request(f"{server.base_url}/mock/reset", data=b"", method="POST")
            with urllib.request.urlopen(reset_req, timeout=5) as resp:
                self.assertTrue(json.loads(resp.read().decode("utf-8"))["reset"])
            self.assertEqual(server.recorded_requests(), [])

    def test_required_and_forbidden_param_validation(self) -> None:
        cfg = {
            "routes": [
                {
                    "path_prefix": "/openai",
                    "provider": "openai",
                    "status_code": 200,
                    "validate": {
                        "required_params": ["model"],
                        "forbidden_params": ["thinking"],
                    },
                }
            ]
        }
        with SupportMockServer(cfg) as server:
            req = urllib.request.Request(
                f"{server.base_url}/openai/v1/chat/completions",
                data=json.dumps({"model": "gpt-6-luna", "thinking": {"type": "enabled"}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            body = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertIn("Unsupported parameter: 'thinking'", body["error"]["message"])


class ReproValidationAndSecurityTests(unittest.TestCase):
    def test_should_offer_repro_and_version_extraction(self) -> None:
        self.assertTrue(
            should_offer_repro(
                "Router fallback from gemini/gemini-3.1-flash-lite (503) to gpt-6-luna fails with "
                "Invalid 'input[5].call_id': string too long (259 > 64) on litellm==1.70.2"
            )
        )
        self.assertEqual(extract_reported_litellm_version("running litellm==1.70.2 on python 3.12"), "1.70.2")
        self.assertEqual(extract_reported_litellm_version("litellm v1.68.1rc1"), "1.68.1rc1")
        self.assertEqual(sanitize_litellm_version("1.70.2"), "1.70.2")
        self.assertEqual(sanitize_litellm_version("1.70.2; rm -rf /"), "latest")
        self.assertFalse(should_offer_repro("how do I set max_budget on a virtual key?"))

    def test_validate_repro_script_blocks_real_keys_and_live_provider_urls(self) -> None:
        self.assertFalse(validate_repro_script("api_key = 'sk-proj-1234567890abcdefghijklmnop'")[0])
        self.assertFalse(validate_repro_script("url = 'https://api.openai.com/v1/chat/completions'")[0])
        self.assertFalse(validate_repro_script("url = 'https://generativelanguage.googleapis.com/v1'")[0])
        self.assertFalse(validate_repro_script("open('/proc/self/environ').read()")[0])
        self.assertFalse(validate_repro_script("import os; os.environ['DISCORD_TOKEN']")[0])
        self.assertFalse(validate_repro_script("def broken(:")[0])
        self.assertTrue(validate_repro_script("import os\nprint(os.environ['MOCK_SERVER_URL'])")[0])

    def test_build_scrubbed_env_strips_all_host_secrets(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "DISCORD_TOKEN": "disc-secret",
                "GITHUB_TOKEN": "ghp_secret",
                "OPENAI_API_KEY": "sk-live-secret",
                "ANTHROPIC_API_KEY": "sk-ant-secret",
                "RENDER_API_KEY": "rnd_secret",
                "DATABASE_URL": "postgres://secret",
            },
            clear=False,
        ):
            env = build_scrubbed_env(
                home_dir="/tmp/repro-test",
                pythonpath="/tmp/repro-test/guard",
                mock_base_url="http://127.0.0.1:49999",
            )
        for forbidden in ("DISCORD_TOKEN", "GITHUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "RENDER_API_KEY", "DATABASE_URL"):
            self.assertNotIn(forbidden, env)
        self.assertEqual(env["MOCK_SERVER_URL"], "http://127.0.0.1:49999")
        self.assertEqual(env["MOCK_OPENAI_API_BASE"], "http://127.0.0.1:49999/openai/v1")

    def test_subprocess_sandbox_hides_host_secrets_and_blocks_non_loopback_network(self) -> None:
        script = r'''
import os
import socket

leaked = [
    k for k in os.environ
    if k.endswith("_TOKEN") or k.endswith("_API_KEY") or (k.endswith("_URL") and not k.startswith("MOCK_"))
]
assert not leaked, f"secrets leaked into sandbox env: {leaked}"

blocked = False
try:
    socket.create_connection(("1.1.1.1", 443), timeout=1)
except PermissionError as err:
    blocked = "outbound network" in str(err).lower()
assert blocked, "non-loopback socket connection was not blocked by sandbox guard"
print("sandbox isolation verified")
'''
        with mock.patch.dict(
            os.environ,
            {"DISCORD_TOKEN": "top-secret-token", "OPENAI_API_KEY": "sk-secret-key"},
            clear=False,
        ):
            result = run_repro_in_subprocess(
                ReproRequest(repro_script=script, timeout_seconds=15),
                memory_limit_mb=256,
                allow_pip_install=False,
            )
        self.assertEqual(result.exit_code, 0, msg=result.stderr or result.error)
        self.assertIn("sandbox isolation verified", result.stdout)
        self.assertGreater(result.duration_seconds, 0.0)

    def test_subprocess_sandbox_enforces_timeout(self) -> None:
        result = run_repro_in_subprocess(
            ReproRequest(repro_script="import time\ntime.sleep(30)\n", timeout_seconds=2),
            memory_limit_mb=256,
            allow_pip_install=False,
        )
        self.assertEqual(result.outcome, "error")
        self.assertIn("timed out", (result.error + result.stderr).lower())
        self.assertFalse(result.reproduced)

    def test_concurrency_limiter_caps_at_one(self) -> None:
        limiter = ReproConcurrencyLimiter(max_concurrent=1)
        entered = threading.Event()
        release = threading.Event()
        results: list[bool] = []

        def _hold():
            ok = limiter.acquire(timeout=1.0)
            results.append(ok)
            if ok:
                try:
                    entered.set()
                    release.wait(timeout=2.0)
                finally:
                    limiter.release()

        t = threading.Thread(target=_hold)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        second_ok = limiter.acquire(timeout=0.05)
        self.assertFalse(second_ok)
        release.set()
        t.join(timeout=2.0)
        self.assertEqual(results, [True])


class GeminiOpenAICallIdEndToEndReproTests(unittest.TestCase):
    def test_e2e_reproduces_259_char_call_id_error_and_verifies_shortening_fix_offline(self) -> None:
        cfg = _make_config(support_repro_backend="subprocess")
        request = ReproRequest(
            repro_script=GEMINI_OPENAI_REPRO_SCRIPT,
            fix_script=GEMINI_OPENAI_FIX_SCRIPT,
            mock_config=gemini_openai_call_id_mock_config(
                gemini_call_id_len=259,
                max_call_id_len=64,
                gemini_first_call_returns_tool_call=True,
            ),
            expected_error="string too long",
            timeout_seconds=20,
        )
        _reset_tracing_state()
        exporter, _provider, _ = _install_in_memory_exporter()
        try:
            with cost_tracking_scope(0.25) as tracker:
                result = run_support_repro(cfg, request, attempt=1, allow_pip_install=False)

            self.assertEqual(result.backend, "subprocess")
            self.assertEqual(result.outcome, "fix_verified")
            self.assertTrue(result.reproduced)
            self.assertTrue(result.fix_tested)
            self.assertTrue(result.fix_verified)
            self.assertIn("Invalid 'input[5].call_id': string too long", result.stderr)
            self.assertIn("maximum length 64", result.stderr)
            self.assertIn("length 259", result.stderr)
            self.assertIn("Fix verified", result.fix_stdout)
            self.assertGreater(result.duration_seconds, 0.0)
            self.assertEqual(tracker.sandbox_runs, 1)

            spans = exporter.get_finished_spans()
            repro_spans = [s for s in spans if s.name == "support_repro"]
            self.assertEqual(len(repro_spans), 1)
            attrs = _span_attrs(repro_spans[0])
            self.assertEqual(attrs["support.repro.backend"], "subprocess")
            self.assertEqual(attrs["support.repro.outcome"], "fix_verified")
            self.assertTrue(attrs["support.repro.reproduced"])
            self.assertTrue(attrs["support.repro.fix_verified"])
        finally:
            _reset_tracing_state()

    def test_e2e_inconsistent_call_id_fix_is_rejected_by_mock(self) -> None:
        cfg = _make_config(support_repro_backend="subprocess")
        request = ReproRequest(
            repro_script=GEMINI_OPENAI_REPRO_SCRIPT,
            fix_script=GEMINI_OPENAI_BROKEN_FIX_SCRIPT,
            mock_config=gemini_openai_call_id_mock_config(
                gemini_call_id_len=259,
                max_call_id_len=64,
                gemini_first_call_returns_tool_call=True,
            ),
            expected_error="string too long",
            timeout_seconds=20,
        )
        result = run_support_repro(cfg, request, attempt=1, allow_pip_install=False)
        self.assertEqual(result.outcome, "fix_failed")
        self.assertTrue(result.reproduced)
        self.assertTrue(result.fix_tested)
        self.assertFalse(result.fix_verified)
        self.assertIn("no tool call found", result.fix_stderr.lower())


class RenderSandboxBackendTests(unittest.TestCase):
    def test_resolve_repro_backend_auto_prefers_render_when_key_present(self) -> None:
        cfg_with_key = _make_config(support_repro_backend="auto", render_api_key="rnd_test_key")
        cfg_without_key = _make_config(support_repro_backend="auto", render_api_key="")
        self.assertEqual(resolve_repro_backend(cfg_with_key, has_mock_render_client=True)[0], "render")
        self.assertEqual(resolve_repro_backend(cfg_without_key)[0], "subprocess")

    def test_render_backend_configures_pypi_egress_scrubs_env_and_terminates_sandbox(self) -> None:
        calls: dict = {"created": None, "copied": [], "cmds": [], "terminated": [], "waited": []}

        class _FakeSandboxes:
            async def create(self, **kwargs):
                calls["created"] = kwargs
                return types.SimpleNamespace(id="sbx-support-001")

            async def wait_until_running(self, sandbox_id, timeout_seconds=60):
                calls["waited"].append((sandbox_id, timeout_seconds))

            async def copy_to(self, sandbox_id, local_path, remote_path):
                with open(local_path, encoding="utf-8") as fh:
                    content = fh.read()
                calls["copied"].append((sandbox_id, remote_path, content))

            async def exec(self, sandbox_id, cmd):
                calls["cmds"].append((sandbox_id, cmd))
                if "run_repro.sh" in cmd:
                    import asyncio
                    await asyncio.sleep(0.05)
                    payload = {
                        "repro_rc": 1,
                        "repro_stdout": "",
                        "repro_stderr": "Invalid 'input[5].call_id': string too long. Expected a string with maximum length 64, but got a string with length 259.",
                        "fix_tested": True,
                        "fix_rc": 0,
                        "fix_stdout": "Fix verified",
                        "fix_stderr": "",
                        "peak_rss_mb": 48.2,
                        "mock_requests_repro": [{"method": "POST", "path": "/openai/v1/responses"}],
                        "mock_requests_fix": [{"method": "POST", "path": "/openai/v1/responses"}],
                    }
                    yield types.SimpleNamespace(data=f"REPRO_RESULT_JSON {json.dumps(payload)}\n")
                    yield types.SimpleNamespace(exit_code=0)
                else:
                    yield types.SimpleNamespace(exit_code=0)

            async def terminate(self, sandbox_id):
                calls["terminated"].append(sandbox_id)

        cfg = _make_config(
            support_repro_backend="render",
            render_api_key="rnd_test_only",
            render_workspace_id="tea-test",
            support_repro_sandbox_plan="1c-2g",
        )
        req = ReproRequest(
            repro_script=GEMINI_OPENAI_REPRO_SCRIPT,
            fix_script=GEMINI_OPENAI_FIX_SCRIPT,
            mock_config=gemini_openai_call_id_mock_config(),
            litellm_version="1.70.2",
            expected_error="string too long",
            timeout_seconds=45,
        )

        with cost_tracking_scope(0.25) as tracker:
            res = run_support_repro(cfg, req, attempt=1, sandboxes_client=_FakeSandboxes())

        self.assertEqual(res.backend, "render")
        self.assertEqual(res.sandbox_id, "sbx-support-001")
        self.assertEqual(res.outcome, "fix_verified")
        self.assertTrue(res.reproduced)
        self.assertTrue(res.fix_verified)
        self.assertEqual(res.peak_rss_mb, 48.2)
        self.assertGreater(res.estimated_cost_usd, 0.0)
        self.assertEqual(tracker.sandbox_runs, 1)
        self.assertEqual(calls["terminated"], ["sbx-support-001"])

        # Verify PyPI-only egress allowlist and scrubbed env.
        created = calls["created"]
        self.assertEqual(created["plan"], "1c-2g")
        self.assertEqual(created["network_policy"]["type"], "allow-list")
        allowed_domains = [r["domain"] for r in created["network_policy"]["rules"]]
        self.assertEqual(allowed_domains, list(REPRO_NETWORK_ALLOWLIST))
        self.assertNotIn("DISCORD_TOKEN", created["env"])
        self.assertNotIn("OPENAI_API_KEY", created["env"])
        self.assertNotIn("RENDER_API_KEY", created["env"])

        # Verify repro_mocks.py, mock_config.json, repro_script.py, fix_script.py, runner, and version pin.
        copied_map = {remote: content for _, remote, content in calls["copied"]}
        self.assertTrue(
            {
                "/root/repro_mocks.py",
                "/root/mock_config.json",
                "/root/repro_script.py",
                "/root/fix_script.py",
                "/root/run_guest_steps.py",
                "/root/run_repro.sh",
                "/root/guard/sitecustomize.py",
            }.issubset(copied_map.keys())
        )
        self.assertIn("litellm==1.70.2", copied_map["/root/run_repro.sh"])


class SupportAgentReproIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        support_agent.reset_support_cooldowns()
        _reset_tracing_state()
        self.exporter, _provider, _ = _install_in_memory_exporter()

    def tearDown(self) -> None:
        _reset_tracing_state()

    def test_model_routing_never_routes_support_reasoning_to_haiku_but_keeps_haiku_for_kb(self) -> None:
        cfg_haiku_legacy = _make_config(
            support_agent_model="anthropic/claude-haiku-4-5",
            review_model="anthropic/claude-sonnet-5-5",
            fast_model="anthropic/claude-haiku-4-5",
        )
        self.assertEqual(support_agent._support_kb_model(cfg_haiku_legacy), "anthropic/claude-haiku-4-5")
        self.assertEqual(support_agent._support_model(cfg_haiku_legacy, tier="SIMPLE"), "anthropic/claude-sonnet-5-5")

        cfg_opus = _make_config(
            support_agent_model="anthropic/claude-opus-5-5",
            review_model="anthropic/claude-sonnet-5-5",
        )
        self.assertEqual(support_agent._support_model(cfg_opus, tier="SIMPLE"), "anthropic/claude-opus-5-5")

        cfg_reasoning = _make_config(
            support_agent_model="",
            review_model="anthropic/claude-sonnet-5-5",
            review_strong_model="anthropic/claude-opus-5-5",
        )
        self.assertEqual(support_agent._support_model(cfg_reasoning, tier="REASONING"), "anthropic/claude-opus-5-5")

    def _make_kb(self, with_routing_doc: bool = True) -> support_agent.LiteLLMKnowledgeBase:
        llms_txt = (
            "- [Router Fallbacks](https://docs.litellm.ai/docs/routing): "
            "Configure fallbacks under router_settings when a deployment returns 503.\n"
            if with_routing_doc
            else ""
        )
        kb = support_agent.LiteLLMKnowledgeBase(
            store=None,
            llms_txt_fetcher=lambda: llms_txt,
            blog_rss_fetcher=lambda: "",
            readme_fetcher=lambda: "",
            doc_page_fetcher=lambda _url: "# Router Fallbacks\nConfigure fallbacks under router_settings.",
        )
        kb.refresh()
        return kb

    def test_support_agent_runs_real_subprocess_repro_and_posts_verified_fix(self) -> None:
        cfg = _make_config(support_repro_backend="subprocess", support_repro_max_runs=2)
        kb = self._make_kb(with_routing_doc=True)

        seen_models: list[str] = []
        seen_tool_names: list[list[str]] = []
        turn = {"n": 0}
        posted: list[tuple[str, str]] = []

        def _fake_responses(model, input_payload, **kwargs):
            turn["n"] += 1
            seen_models.append(model)
            seen_tool_names.append([t["name"] for t in (kwargs.get("tools") or [])])
            if turn["n"] == 1:
                return _fake_responses_tool_call(
                    "call_repro_1",
                    "run_support_repro",
                    {
                        "repro_script": GEMINI_OPENAI_REPRO_SCRIPT,
                        "fix_script": GEMINI_OPENAI_FIX_SCRIPT,
                        "mock_config": gemini_openai_call_id_mock_config(
                            gemini_call_id_len=259,
                            max_call_id_len=64,
                            gemini_first_call_returns_tool_call=True,
                        ),
                        "expected_error": "string too long",
                    },
                    response_id="resp_repro_1",
                )
            # Confirm tool output was fed back to the model with verified repro & fix.
            items = input_payload if isinstance(input_payload, list) else []
            tool_outputs = [item for item in items if isinstance(item, dict) and item.get("type") == "function_call_output"]
            self.assertTrue(tool_outputs)
            tool_payload = json.loads(tool_outputs[-1]["output"])
            self.assertEqual(tool_payload["outcome"], "fix_verified")
            self.assertTrue(tool_payload["reproduced"])
            self.assertTrue(tool_payload["fix_verified"])

            return _fake_responses_tool_call(
                "call_decide_1",
                "submit_support_decision",
                {
                    "action": "reply",
                    "confidence": 0.94,
                    "reply": (
                        "reproduced this in a mock sandbox: gemini 3 emits 259-char call_ids with packed "
                        "thought_signatures, so openai rejects them on 503 fallback (>64 chars). "
                        "rewriting tool call_ids consistently across assistant tool_calls and tool messages "
                        "with a reversible sha256 map verified clean against mocks:\n"
                        "```python\n"
                        "short_id = f'call_{hashlib.sha256(cid.encode()).hexdigest()[:24]}'\n"
                        "```\n"
                        "https://docs.litellm.ai/docs/routing"
                    ),
                    "citations": ["https://docs.litellm.ai/docs/routing"],
                },
                response_id="resp_decide_1",
            )

        question = (
            "Router fallback from gemini_router (gemini/gemini-3.1-flash-lite) to gpt-6-luna fails on 503 with "
            "Invalid 'input[5].call_id': string too long. Expected a string with maximum length 64, "
            "but got a string with length 259."
        )
        outcome = support_agent.answer_support_question(
            cfg,
            "chan-support",
            question,
            kb=kb,
            responses_fn=_fake_responses,
            rerank_fn=lambda _sys, _usr: '{"indices":[1]}',
            poster=lambda ch, body: posted.append((ch, body)) or {"id": "msg-repro-1"},
            bypass_cooldown=True,
            fetch_pages=False,
        )

        self.assertEqual(outcome.action, "reply")
        self.assertTrue(outcome.posted)
        self.assertEqual(outcome.repro_runs, 1)
        self.assertEqual(outcome.repro_outcome, "fix_verified")
        self.assertTrue(outcome.repro_reproduced)
        self.assertTrue(outcome.repro_fix_verified)
        self.assertEqual(outcome.repro_backend, "subprocess")
        self.assertEqual(seen_models, ["anthropic/claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"])
        self.assertIn("run_support_repro", seen_tool_names[0])
        self.assertEqual(len(posted), 1)
        self.assertIn("sha256", posted[0][1])

        spans = self.exporter.get_finished_spans()
        names = [s.name for s in spans]
        self.assertIn("aria-support", names)
        self.assertIn("support_repro", names)
        root = [s for s in spans if s.name == "aria-support"][-1]
        root_attrs = _span_attrs(root)
        self.assertEqual(root_attrs["support.repro.runs"], 1)
        self.assertTrue(root_attrs["support.repro.reproduced"])
        self.assertTrue(root_attrs["support.repro.fix_verified"])

    def test_support_agent_enforces_max_repro_runs_cap(self) -> None:
        cfg = _make_config(support_repro_backend="subprocess", support_repro_max_runs=2)
        kb = self._make_kb(with_routing_doc=False)
        runner_calls = {"n": 0}
        tool_results: list[dict] = []
        turn = {"n": 0}

        def _fake_runner(req: ReproRequest, *, attempt: int = 1) -> ReproResult:
            runner_calls["n"] += 1
            return ReproResult(
                outcome="not_reproduced",
                reproduced=False,
                backend="subprocess",
                exit_code=0,
                duration_seconds=0.1,
            )

        def _fake_responses(_model, input_payload, **kwargs):
            turn["n"] += 1
            items = input_payload if isinstance(input_payload, list) else []
            outputs = [item for item in items if isinstance(item, dict) and item.get("type") == "function_call_output"]
            if outputs:
                tool_results.append(json.loads(outputs[-1]["output"]))
            tool_choice = kwargs.get("tool_choice")
            if isinstance(tool_choice, dict) and tool_choice.get("name") == "submit_support_decision":
                return _fake_responses_tool_call(
                    "call_decide",
                    "submit_support_decision",
                    {
                        "action": "flag_maintainer",
                        "confidence": 0.4,
                        "reply": "could not reproduce this in a sandbox, flagging a maintainer to take a look.",
                        "citations": [],
                    },
                    response_id="resp_final",
                )
            return _fake_responses_tool_call(
                f"call_repro_{turn['n']}",
                "run_support_repro",
                {"repro_script": "print('attempt')"},
                response_id=f"resp_{turn['n']}",
            )

        outcome = support_agent.answer_support_question(
            cfg,
            "chan-support",
            "getting weird 500 traceback with litellm router fallback",
            kb=kb,
            responses_fn=_fake_responses,
            repro_runner=_fake_runner,
            poster=lambda _ch, _body: {"id": "msg-flag-1"},
            bypass_cooldown=True,
            fetch_pages=False,
        )
        # Only 2 repro attempts executed; 3rd was capped by max_lookup_rounds / limit_reached.
        self.assertEqual(runner_calls["n"], 2)
        self.assertEqual(outcome.repro_runs, 2)
        self.assertEqual(outcome.action, "flag_maintainer")

    def test_support_agent_blocks_unverified_repro_claims_when_repro_never_ran(self) -> None:
        cfg = _make_config(support_repro_backend="subprocess", support_repro_max_runs=2)
        kb = self._make_kb(with_routing_doc=True)
        posted: list[str] = []

        def _fake_responses(_model, _input_payload, **_kwargs):
            return _fake_responses_tool_call(
                "call_decide",
                "submit_support_decision",
                {
                    "action": "reply",
                    "confidence": 0.9,
                    "reply": "I reproduced this in a sandbox and verified the fix in a sandbox.",
                    "citations": ["https://docs.litellm.ai/docs/routing"],
                },
            )

        outcome = support_agent.answer_support_question(
            cfg,
            "chan-support",
            "getting 503 error on router fallback",
            kb=kb,
            responses_fn=_fake_responses,
            rerank_fn=lambda _s, _u: '{"indices":[1]}',
            poster=lambda _ch, body: posted.append(body) or {"id": "msg-1"},
            bypass_cooldown=True,
            fetch_pages=False,
        )
        self.assertEqual(outcome.repro_runs, 0)
        self.assertEqual(outcome.action, "flag_maintainer")
        self.assertIn("haven't reproduced", posted[0])


if __name__ == "__main__":
    unittest.main()
