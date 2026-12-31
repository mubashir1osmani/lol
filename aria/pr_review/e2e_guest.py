"""Guest scripts and mock-only proxy configuration uploaded into Render Sandboxes.

Every constant here encodes the verified fixes from FINDINGS.md:
- Exact 10-host egress allow-list (GitHub, PyPI, Rustup, Crates.io)
- Strict allowlisted guest environment (never RENDER_API_KEY, RENDER_WORKSPACE_ID,
  or real provider API keys)
- Python 3.13 via uv (avoids Debian 12's Python 3.11.2 proxy crash)
- ``127.0.0.1 localhost`` in ``/etc/hosts``
- Throwaway random master key generated inside the sandbox
- ``pytest-socket`` and unit test dependencies
- Local mock OpenAI-compatible server on ``127.0.0.1:4010``
- Reverse-apply control run (``git apply -R --include='litellm/*'``)
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import re
import shlex

from aria.pr_review.e2e_judge import PRCheckSpec

# Exact network allow-list from the verified PoC (including Rust extension build hosts).
E2E_NETWORK_ALLOWLIST: tuple[str, ...] = (
    "github.com",
    "codeload.github.com",
    "*.githubusercontent.com",
    "pypi.org",
    "files.pythonhosted.org",
    "static.rust-lang.org",
    "sh.rustup.rs",
    "index.crates.io",
    "static.crates.io",
    "crates.io",
)

# Strict allowlisted environment sent to sandboxes. Never includes host secrets.
GUEST_ENV: dict[str, str] = {
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_TELEMETRY": "False",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PYTHONPATH": "/root/litellm",
}

STANDARD_CHECK_NAMES: tuple[str, ...] = (
    "health_liveliness",
    "v1_models",
    "chat_completions",
    "chat_completions_stream",
    "responses_nonstream",
)

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_TEST_DEPS = "pytest pytest-asyncio pytest-socket pytest-mock httpx respx"


def _valid_repo(repository: str) -> str:
    repo = str(repository or "BerriAI/litellm").strip()
    if not _REPO_RE.fullmatch(repo):
        raise ValueError(f"Invalid repository name: {repository!r}")
    return repo


def build_install_script(repository: str, *, pr_number: int | None = None) -> str:
    """Build guest ``install.sh`` for either ``main`` (nightly base) or a PR head."""
    repo = _valid_repo(repository)
    repo_url = f"https://github.com/{repo}.git"
    if pr_number is not None:
        if not isinstance(pr_number, int) or pr_number <= 0:
            raise ValueError("pr_number must be a positive integer")
        fetch_block = (
            f"mkdir -p /root/litellm\n"
            f"cd /root/litellm\n"
            f"git init -q\n"
            f"git remote add origin {shlex.quote(repo_url)}\n"
            f"git fetch --depth 1 origin pull/{pr_number}/head:pr-{pr_number}\n"
            f"git checkout -q -f pr-{pr_number}\n"
        )
    else:
        fetch_block = (
            f"git clone --depth 1 --branch main {shlex.quote(repo_url)} /root/litellm\n"
            f"cd /root/litellm\n"
        )

    return f"""#!/usr/bin/env bash
set -euo pipefail

grep -qE '^127\\.0\\.0\\.1[[:space:]].*\\blocalhost\\b' /etc/hosts || echo '127.0.0.1 localhost' >> /etc/hosts

t_start=$(date +%s.%N)
rm -rf /root/litellm
{fetch_block}
t_clone=$(date +%s.%N)
awk "BEGIN {{printf \\"PHASE clone %.1f\\n\\", $t_clone - $t_start}}"

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --no-cache-dir --quiet uv
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

uv python install 3.13
uv venv --python 3.13 /root/venv

t_pip0=$(date +%s.%N)
uv pip install --python /root/venv/bin/python -e '/root/litellm[proxy]'
t_pip1=$(date +%s.%N)
awk "BEGIN {{printf \\"PHASE pip_proxy %.1f\\n\\", $t_pip1 - $t_pip0}}"

t_test0=$(date +%s.%N)
uv pip install --python /root/venv/bin/python {_TEST_DEPS}
t_test1=$(date +%s.%N)
awk "BEGIN {{printf \\"PHASE pip_test %.1f\\n\\", $t_test1 - $t_test0}}"

git -C /root/litellm rev-parse HEAD > /root/.base_commit_sha
echo "BASE_SHA $(cat /root/.base_commit_sha)"
"""


def build_checkout_pr_script(repository: str, pr_number: int) -> str:
    """Build guest ``checkout_pr.sh`` to fast-fetch a PR head on a restored base snapshot."""
    repo = _valid_repo(repository)
    if not isinstance(pr_number, int) or pr_number <= 0:
        raise ValueError("pr_number must be a positive integer")
    repo_url = f"https://github.com/{repo}.git"
    return f"""#!/usr/bin/env bash
set -euo pipefail

grep -qE '^127\\.0\\.0\\.1[[:space:]].*\\blocalhost\\b' /etc/hosts || echo '127.0.0.1 localhost' >> /etc/hosts

t0=$(date +%s.%N)
cd /root/litellm
git remote set-url origin {shlex.quote(repo_url)}
git fetch --depth 1 origin pull/{pr_number}/head:pr-{pr_number}
git checkout -q -f pr-{pr_number}
t1=$(date +%s.%N)
awk "BEGIN {{printf \\"PHASE checkout_pr %.1f\\n\\", $t1 - $t0}}"
/root/venv/bin/python -c "import litellm"
"""


def build_config_yaml(pr_check: PRCheckSpec | None = None) -> str:
    """Render mock-only LiteLLM proxy config.yaml (zero real keys or external endpoints)."""
    entries: list[dict[str, object]] = [
        {
            "model_name": "mock-gpt",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "mock_response": "Hello from a mocked LiteLLM deployment",
            },
        },
        {
            "model_name": "mock-delay",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "mock_response": "Hello after mock delay",
                "mock_delay": 2.0,
            },
        },
        {
            "model_name": "fake-openai",
            "litellm_params": {
                "model": "openai/fake-gpt-4o",
                "api_base": "http://127.0.0.1:4010/v1",
                "api_key": "sk-local-fake-only",
            },
        },
    ]
    if pr_check is not None and isinstance(pr_check.extra_model_entry, dict):
        name = str(pr_check.extra_model_entry.get("model_name") or "")
        if name and name not in {"mock-gpt", "mock-delay", "fake-openai"}:
            entries.append(pr_check.extra_model_entry)

    # Render clean YAML without requiring PyYAML on the host.
    lines = ["model_list:"]
    for entry in entries:
        lines.append(f"  - model_name: {json.dumps(entry['model_name'])}")
        lines.append("    litellm_params:")
        params = entry["litellm_params"]
        if isinstance(params, dict):
            for key, val in params.items():
                lines.append(f"      {key}: {json.dumps(val)}")
    lines.extend([
        "litellm_settings:",
        "  drop_params: true",
        "",
    ])
    return "\n".join(lines)


def build_fake_openai_server_script() -> str:
    """Return a zero-dependency local fake OpenAI-compatible HTTP server on 127.0.0.1:4010."""
    return """#!/usr/bin/env python3
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, _fmt, *_args):
        return

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            return {}

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send_json(200, {"status": "ok"})
            return
        if self.path.startswith("/v1/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": "fake-gpt-4o", "object": "model", "owned_by": "local-fake"}],
                },
            )
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        body = self._read_json()
        model = str(body.get("model") or "fake-gpt-4o")
        stream = bool(body.get("stream", False))
        now = int(time.time())

        if self.path.startswith("/v1/chat/completions"):
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for token in ("Hello ", "from ", "local ", "fake ", "OpenAI"):
                    chunk = {
                        "id": "chatcmpl-fake-1",
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": token}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\\n\\n".encode("utf-8"))
                    self.wfile.flush()
                done_chunk = {
                    "id": "chatcmpl-fake-1",
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done_chunk)}\\n\\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\\n\\n")
                self.wfile.flush()
                return
            self._send_json(
                200,
                {
                    "id": "chatcmpl-fake-1",
                    "object": "chat.completion",
                    "created": now,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hello from local fake OpenAI"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                },
            )
            return

        if self.path.startswith("/v1/responses"):
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                events = [
                    ("response.created", {"type": "response.created", "response": {"id": "resp_fake_1", "status": "in_progress"}}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Hello from local fake OpenAI"}),
                    ("response.completed", {"type": "response.completed", "response": {"id": "resp_fake_1", "status": "completed"}}),
                ]
                for ev_name, payload in events:
                    self.wfile.write(f"event: {ev_name}\\ndata: {json.dumps(payload)}\\n\\n".encode("utf-8"))
                    self.wfile.flush()
                return
            self._send_json(
                200,
                {
                    "id": "resp_fake_1",
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "output": [
                        {
                            "id": "msg_fake_1",
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Hello from local fake OpenAI"}],
                        }
                    ],
                },
            )
            return

        if self.path.startswith("/v1/embeddings"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1] * 8}],
                    "model": model,
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                },
            )
            return

        self._send_json(404, {"error": {"message": "unsupported fake endpoint"}})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 4010), FakeOpenAIHandler)
    server.serve_forever()
"""


def build_boot_proxy_script() -> str:
    """Build guest ``boot_proxy.sh`` generating a throwaway master key inside the sandbox."""
    return """#!/usr/bin/env bash
set -euo pipefail

grep -qE '^127\\.0\\.0\\.1[[:space:]].*\\blocalhost\\b' /etc/hosts || echo '127.0.0.1 localhost' >> /etc/hosts

pkill -f 'litellm.*--port 4000' 2>/dev/null || true
pkill -f 'fake_openai_server.py' 2>/dev/null || true
sleep 0.5

if [ ! -f /root/.e2e_master_key ]; then
    /root/venv/bin/python -c 'import secrets; print("sk-e2e-" + secrets.token_hex(16))' > /root/.e2e_master_key
    chmod 600 /root/.e2e_master_key
fi

setsid nohup /root/venv/bin/python /root/fake_openai_server.py > /root/fake_openai.log 2>&1 < /dev/null &
for _ in $(seq 1 20); do
    if curl -sf --max-time 2 http://127.0.0.1:4010/health >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

export LITELLM_MASTER_KEY="$(cat /root/.e2e_master_key)"
t0=$(date +%s.%N)
setsid nohup /root/venv/bin/litellm --config /root/config.yaml --host 127.0.0.1 --port 4000 > /root/proxy.log 2>&1 < /dev/null &

for _ in $(seq 1 220); do
    if curl -sf --max-time 2 http://127.0.0.1:4000/health/liveliness >/dev/null 2>&1; then
        t1=$(date +%s.%N)
        awk "BEGIN {printf \\"PHASE proxy_boot %.1f\\n\\", $t1 - $t0}"
        exit 0
    fi
    sleep 0.5
done

echo "Proxy failed to become live within 110s"
tail -n 60 /root/proxy.log 2>/dev/null || true
exit 1
"""


def build_requests_test_script() -> str:
    """Build guest ``requests_test.py`` running standard checks + optional declarative PR check."""
    return """#!/usr/bin/env python3
import json
import os
import sys
import time
import httpx

BASE = "http://127.0.0.1:4000"
KEY = open("/root/.e2e_master_key", "r", encoding="utf-8").read().strip()
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}


def _clip(text, limit=180):
    s = " ".join(str(text or "").split())
    return s[:limit]


def run_health_liveliness(client):
    r = client.get(f"{BASE}/health/liveliness")
    ok = r.status_code == 200
    return ok, _clip(r.text, 80)


def run_v1_models(client):
    r = client.get(f"{BASE}/v1/models", headers=HEADERS)
    if r.status_code != 200:
        return False, f"HTTP {r.status_code}: {_clip(r.text, 100)}"
    data = r.json()
    ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
    ok = "mock-gpt" in ids
    return ok, f"models={ids[:8]}"


def run_chat_completions(client):
    r = client.post(
        f"{BASE}/v1/chat/completions",
        headers=HEADERS,
        json={"model": "mock-gpt", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    if r.status_code != 200:
        return False, f"HTTP {r.status_code}: {_clip(r.text, 120)}"
    data = r.json()
    content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
    return bool(content), _clip(content, 100)


def run_chat_completions_stream(client):
    chunks = []
    with client.stream(
        "POST",
        f"{BASE}/v1/chat/completions",
        headers=HEADERS,
        json={"model": "mock-gpt", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    ) as r:
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        for line in r.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
                delta = (((ev.get("choices") or [{}])[0]).get("delta") or {}).get("content")
                if delta:
                    chunks.append(delta)
            except Exception:
                continue
    text = "".join(chunks)
    return bool(chunks and text), f"{len(chunks)} chunks: {_clip(text, 80)}"


def run_responses_nonstream(client):
    r = client.post(
        f"{BASE}/v1/responses",
        headers=HEADERS,
        json={"model": "mock-gpt", "input": "hi", "stream": False},
    )
    if r.status_code != 200:
        return False, f"HTTP {r.status_code}: {_clip(r.text, 120)}"
    data = r.json()
    ok = isinstance(data, dict) and bool(data.get("id"))
    return ok, f"id={_clip(data.get('id', ''), 40)}"


def run_pr_check(client, spec):
    if spec.get("requires_real_key"):
        return "skipped", spec.get("skip_reason") or "skipped: needs real key"
    method = str(spec.get("method") or "POST").upper()
    path = str(spec.get("path") or "/v1/chat/completions")
    payload = spec.get("payload")
    stream = bool(spec.get("stream", False))
    expect_status = int(spec.get("expect_status") or 200)
    expect_contains = str(spec.get("expect_contains") or "")
    expect_events = list(spec.get("expect_event_types") or [])
    min_first = spec.get("min_first_event_seconds")

    url = f"{BASE}{path}"
    if stream:
        t0 = time.monotonic()
        first_s = None
        ev_types = []
        raw_lines = []
        with client.stream(method, url, headers=HEADERS, json=payload) as r:
            if r.status_code != expect_status:
                return "fail", f"HTTP {r.status_code} (expected {expect_status})"
            for line in r.iter_lines():
                if not line:
                    continue
                if first_s is None:
                    first_s = round(time.monotonic() - t0, 2)
                raw_lines.append(line)
                if line.startswith("event:"):
                    ev_types.append(line[6:].strip())
                elif line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str and data_str != "[DONE]":
                        try:
                            obj = json.loads(data_str)
                            if isinstance(obj, dict) and obj.get("type"):
                                t = str(obj["type"])
                                if not ev_types or ev_types[-1] != t:
                                    ev_types.append(t)
                        except Exception:
                            pass
        joined = "\\n".join(raw_lines)
        if not raw_lines:
            return "fail", "empty SSE stream"
        if "response.failed" in ev_types and "response.failed" not in expect_events:
            return "fail", f"stream returned response.failed after {first_s}s"
        for required_ev in expect_events:
            if required_ev not in ev_types:
                return "fail", f"missing SSE event {required_ev} (got {ev_types[:6]})"
        if expect_contains and expect_contains not in joined:
            return "fail", f"expected text not found in stream"
        if min_first is not None and (first_s is None or first_s < float(min_first)):
            return "fail", f"first event at {first_s}s (< {min_first}s)"
        detail = f"first_event_after={first_s}s n={len(ev_types)} types={ev_types[:3]}..{ev_types[-2:]}"
        return "pass", _clip(detail, 140)

    r = client.request(method, url, headers=HEADERS, json=payload if method == "POST" else None)
    if r.status_code != expect_status:
        return "fail", f"HTTP {r.status_code} (expected {expect_status}): {_clip(r.text, 100)}"
    if expect_contains and expect_contains not in r.text:
        return "fail", f"response missing expected text"
    return "pass", _clip(r.text, 120)


def main():
    wanted = set(sys.argv[1:])
    standard = [
        ("health_liveliness", run_health_liveliness),
        ("v1_models", run_v1_models),
        ("chat_completions", run_chat_completions),
        ("chat_completions_stream", run_chat_completions_stream),
        ("responses_nonstream", run_responses_nonstream),
    ]
    pr_spec = None
    if os.path.exists("/root/pr_check.json"):
        with open("/root/pr_check.json", "r", encoding="utf-8") as fh:
            pr_spec = json.load(fh)

    results = []
    with httpx.Client(timeout=45.0) as client:
        for name, fn in standard:
            if wanted and name not in wanted:
                continue
            t0 = time.monotonic()
            try:
                ok, detail = fn(client)
                status = "pass" if ok else "fail"
            except Exception as exc:
                status = "fail"
                detail = f"{type(exc).__name__}: {_clip(exc, 120)}"
            results.append({"check": name, "status": status, "seconds": round(time.monotonic() - t0, 2), "detail": detail})

        if isinstance(pr_spec, dict) and pr_spec.get("name"):
            name = str(pr_spec["name"])
            if not wanted or name in wanted:
                t0 = time.monotonic()
                try:
                    status, detail = run_pr_check(client, pr_spec)
                except Exception as exc:
                    status = "fail"
                    detail = f"{type(exc).__name__}: {_clip(exc, 120)}"
                secs = None if status == "skipped" else round(time.monotonic() - t0, 2)
                results.append({"check": name, "status": status, "seconds": secs, "detail": detail})

    print("RESULTS_JSON " + json.dumps(results))


if __name__ == "__main__":
    main()
"""


def build_control_script(
    repository: str,
    pr_number: int,
    check_names: Sequence[str],
    *,
    has_uploaded_diff: bool = False,
) -> str:
    """Build guest ``control_revert_pr.sh`` to reverse-apply the PR diff and re-run checks."""
    repo = _valid_repo(repository)
    if not isinstance(pr_number, int) or pr_number <= 0:
        raise ValueError("pr_number must be a positive integer")
    safe_checks = " ".join(shlex.quote(c) for c in check_names if c)
    diff_fetch = (
        "test -s /root/pr.diff"
        if has_uploaded_diff
        else f"curl -sfL https://github.com/{repo}/pull/{pr_number}.diff -o /root/pr.diff"
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail

cd /root/litellm
trap 'git checkout -- litellm >/dev/null 2>&1 || true' EXIT

{diff_fetch}
if ! git apply -R --include='litellm/*' /root/pr.diff 2>/root/control_apply.err; then
    echo "CONTROL_APPLY_FAILED $(head -c 200 /root/control_apply.err | tr '\\n' ' ')"
    exit 0
fi

bash /root/boot_proxy.sh 2>&1 | tail -n 5
/root/venv/bin/python /root/requests_test.py {safe_checks}
"""


def build_targeted_pytest_script(
    touched_tests: Sequence[str],
    changed_modules: Sequence[str],
    *,
    max_files: int = 8,
) -> str:
    """Build guest ``run_targeted_tests.py`` that discovers and runs PR touched + module unit tests."""
    payload = json.dumps(
        {
            "touched_tests": [str(p) for p in touched_tests if str(p).strip()],
            "changed_modules": [str(p) for p in changed_modules if str(p).strip()],
            "max_files": max(1, min(20, int(max_files))),
        },
        ensure_ascii=False,
    )
    return f"""#!/usr/bin/env python3
import json
import os
import subprocess
import sys

SPEC = {payload}
ROOT = "/root/litellm"
SKIP_TOKENS = (
    "load_test", "loadtest", "stress", "benchmark", "e2e",
    "live_", "/live/", "integration_test", "/integration/",
)
GENERIC_STEMS = {{
    "utils", "main", "common", "types", "base", "helpers",
    "client", "transformation", "handler", "config", "init",
}}


def is_unit_test(rel):
    low = rel.lower()
    if not low.startswith("tests/") or not low.endswith(".py"):
        return False
    base = os.path.basename(low)
    if base in ("conftest.py", "__init__.py"):
        return False
    if not (base.startswith("test_") or base.endswith("_test.py")):
        return False
    return not any(tok in low for tok in SKIP_TOKENS)


def discover():
    max_files = int(SPEC["max_files"])
    touched = []
    for rel in SPEC["touched_tests"]:
        if os.path.isfile(os.path.join(ROOT, rel)):
            touched.append(rel)
    touched = touched[:max_files]

    modules = SPEC["changed_modules"]
    stems = []
    dotted_modules = []
    for mod in modules:
        if not mod.endswith(".py"):
            continue
        dotted = mod[:-3].replace("/", ".")
        dotted_modules.append(dotted)
        stem = os.path.basename(mod)[:-3].lower()
        if len(stem) >= 4 and stem not in GENERIC_STEMS and stem not in stems:
            stems.append(stem)
        elif mod.startswith("litellm/llms/"):
            parts = mod.split("/")
            if len(parts) >= 3 and len(parts[2]) >= 3 and parts[2].lower() not in stems:
                stems.append(parts[2].lower())

    module_matched = []
    if modules and len(touched) < max_files:
        search_roots = [
            os.path.join(ROOT, "tests", "test_litellm"),
            os.path.join(ROOT, "tests", "proxy_unit_tests"),
            os.path.join(ROOT, "tests", "litellm"),
        ]
        seen = set(touched)
        candidates = []
        for sroot in search_roots:
            if not os.path.isdir(sroot):
                continue
            for dirpath, _dirnames, filenames in os.walk(sroot):
                for fname in sorted(filenames):
                    full = os.path.join(dirpath, fname)
                    rel = os.path.relpath(full, ROOT).replace(os.sep, "/")
                    if rel in seen or not is_unit_test(rel):
                        continue
                    base = fname[:-3].lower()
                    score = 0
                    for st in stems:
                        if base == f"test_{{st}}":
                            score = max(score, 3)
                        elif f"_{{st}}" in base or f"{{st}}_" in base:
                            score = max(score, 2)
                    if score == 0 and dotted_modules:
                        try:
                            with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                                head = fh.read(2500)
                            if any(dm in head for dm in dotted_modules):
                                score = 1
                        except Exception:
                            pass
                    if score > 0:
                        candidates.append((-score, rel))
        candidates.sort()
        for _neg_score, rel in candidates:
            if rel in seen:
                continue
            seen.add(rel)
            module_matched.append(rel)
            if len(touched) + len(module_matched) >= max_files:
                break

    selected = (touched + module_matched)[:max_files]
    return touched, module_matched, selected


def main():
    touched, module_matched, selected = discover()
    print("TARGETED_TESTS_JSON " + json.dumps({{
        "touched": touched,
        "module_matched": module_matched,
        "selected": selected,
    }}))
    if not selected:
        sys.exit(5)
    cmd = [
        "/root/venv/bin/python",
        "-m",
        "pytest",
        "--tb=short",
        "-q",
        "-p",
        "no:cacheprovider",
        "--disable-socket",
        "--allow-hosts=127.0.0.1,localhost",
        *selected,
    ]
    proc = subprocess.run(cmd, cwd=ROOT)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
"""
