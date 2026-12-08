"""Isolated sandbox runner for reproducing LiteLLM support errors and verifying candidate fixes.

Supports two backends:
1. **Render Sandboxes** (preferred when ``RENDER_API_KEY`` is configured): offloads
   ``pip install litellm`` and Python execution into a disposable ``1c-2g`` Linux
   microVM via ``render==1.11.0`` (lazy-imported), keeping the 512 MiB Render worker's
   memory flat with a strict PyPI-only egress allow-list and zero host secrets.
2. **Locked-down local subprocess sandbox** (fallback when ``RENDER_API_KEY`` is
   unset or ``SUPPORT_REPRO_BACKEND=subprocess``): temp dir, scrubbed allowlist env,
   wall-clock timeout, CPU/file/descriptor/memory limits + live RSS monitor sized for
   a 512 MiB worker, loopback-only socket guard during script execution (PyPI-only
   during optional install), and hard concurrency cap of 1 repro at a time.

Never uses real provider API keys or hits real provider endpoints. All repros run
against ``aria.support.repro_mocks.SupportMockServer`` on ``127.0.0.1``.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

from aria.core.async_loop import run_coro_sync
from aria.core.tracing import (
    OPENINFERENCE_SPAN_KIND_TOOL,
    child_span,
    current_agent_span,
    log_decision,
)
from aria.pr_review.review_agent import redact
from aria.pr_review.review_llm import active_cost_tracker, estimate_sandbox_cost_usd
from aria.support.repro_mocks import SupportMockServer, validate_mock_config

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None  # type: ignore[assignment]

REPRO_NETWORK_ALLOWLIST: tuple[str, ...] = (
    "pypi.org",
    "files.pythonhosted.org",
)

DEFAULT_REPRO_TIMEOUT_SECONDS = 90
DEFAULT_REPRO_MEMORY_MB = 256
DEFAULT_REPRO_CPU_SECONDS = 30
DEFAULT_REPRO_MAX_RUNS = 2
DEFAULT_REPRO_PLAN = "1c-2g"
DEFAULT_SUPPORT_MAX_COST_USD = 0.25

_MAX_SCRIPT_CHARS = 16_000
_MAX_OUTPUT_CHARS = 2_500
_REPRO_RESULT_RE = re.compile(r"^REPRO_RESULT_JSON\s+(.*)$", re.M)
_SAFE_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}(?:(?:a|b|rc|post|dev)[0-9]+)?$")

_FORBIDDEN_ENV_SUBSTRINGS: tuple[str, ...] = (
    "RENDER_API_KEY",
    "RENDER_WORKSPACE_ID",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_API_KEY",
    "COHERE_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "XAI_API_KEY",
    "TYPESAFE_API_KEY",
    "AWS_SECRET",
    "AWS_ACCESS_KEY",
    "GITHUB_TOKEN",
    "GITHUB_ACTOR_TOKEN",
    "DISCORD_TOKEN",
    "DISCORD_BOT_TOKEN",
    "DISCORD_PUBLIC_KEY",
    "LENS_TRACING_KEY",
    "LENS_ADMIN_TOKEN",
    "INTERNAL_API_TOKEN",
    "ARIA_EVAL_TOKEN",
    "DATABASE_URL",
)

_FORBIDDEN_SCRIPT_ENV_NAMES: tuple[str, ...] = (
    "RENDER_API_KEY",
    "RENDER_WORKSPACE_ID",
    "AWS_SECRET",
    "AWS_ACCESS_KEY",
    "GITHUB_TOKEN",
    "GITHUB_ACTOR_TOKEN",
    "DISCORD_TOKEN",
    "DISCORD_BOT_TOKEN",
    "DISCORD_PUBLIC_KEY",
    "LENS_TRACING_KEY",
    "LENS_ADMIN_TOKEN",
    "INTERNAL_API_TOKEN",
    "ARIA_EVAL_TOKEN",
    "DATABASE_URL",
)

_REAL_PROVIDER_HOSTS: tuple[str, ...] = (
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "api.cohere.ai",
    "api.cohere.com",
    "api.mistral.ai",
    "api.groq.com",
    "api.x.ai",
    "bedrock-runtime.",
    "openai.azure.com",
)

_REAL_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:ant|proj|live|svcacct)-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bsk-(?!mock|test|fake|local|dummy|e2e)[A-Za-z0-9]{24,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\brnd_[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}"),
)

_FORBIDDEN_SCRIPT_SNIPPETS: tuple[str, ...] = (
    "/proc/self/environ",
    "/proc/1/environ",
    "/etc/shadow",
)

_REPRO_ELIGIBLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"traceback\s*\(most recent call last\)", re.I),
    re.compile(r'File\s+"[^"]+",\s+line\s+\d+'),
    re.compile(
        r"\b(?:BadRequestError|InternalServerError|ServiceUnavailableError|APIConnectionError|"
        r"APIError|RateLimitError|AuthenticationError|UnprocessableEntityError|"
        r"ModuleNotFoundError|ImportError|AttributeError|TypeError|ValueError|KeyError|"
        r"RuntimeError|ValidationError|JSONDecodeError)\b"
    ),
    re.compile(r"\bInvalid\s+['\"][^'\"]{1,80}['\"]"),
    re.compile(r"\b(?:string too long|expected a string|no module named|maximum length \d+)\b", re.I),
    re.compile(r"\b(?:call_id|thought_signature|tool_call_id|tool_calls)\b", re.I),
    re.compile(r"\b(?:model_list|router_settings|litellm_params)\s*:"),
    re.compile(r"\blitellm\.(?:completion|acompletion|responses|aresponses|Router)\s*\("),
    re.compile(r"```(?:yaml|yml|python|py|json|bash|sh)?\s*\n[\s\S]{15,}?```"),
    re.compile(
        r"\b(?:500|502|503|504|400|422)\b.{0,120}\b(?:fallback|rejected|error|exception|fail|traceback|invalid|crash)\b",
        re.I | re.S,
    ),
    re.compile(
        r"\b(?:fallback|rejected|error|exception|crash-?loop|failing with)\b.{0,120}\b(?:500|502|503|504|400|422)\b",
        re.I | re.S,
    ),
)

_VERSION_EXTRACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\blitellm\s*(?:==|@|v)?\s*([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:(?:a|b|rc|post|dev)[0-9]+)?)\b", re.I),
    re.compile(r"\b(?:version|ver|upgrad(?:e|ing)\s+to|in|on)\s+v?([0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc|post|dev)[0-9]+)?)\b", re.I),
)


class ReproConcurrencyLimiter:
    """Thread-safe semaphore bounding concurrent support repros (hard max 1)."""

    def __init__(self, max_concurrent: int = 1) -> None:
        self.max_concurrent = max(1, min(1, int(max_concurrent)))
        self._sem = threading.BoundedSemaphore(self.max_concurrent)

    def acquire(self, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._sem.acquire()
        return self._sem.acquire(timeout=max(0.0, float(timeout)))

    def release(self) -> None:
        self._sem.release()


_REPRO_LIMITER = ReproConcurrencyLimiter(1)
_FALLBACK_WARNED = False


def _reset_runtime_state_for_tests() -> None:
    global _FALLBACK_WARNED
    _FALLBACK_WARNED = False


@dataclass(frozen=True)
class ReproRequest:
    """Inputs for one isolated support repro (and optional candidate fix check)."""

    repro_script: str
    fix_script: str = ""
    mock_config: dict[str, Any] | None = None
    litellm_version: str = "latest"
    expected_error: str = ""
    timeout_seconds: int = DEFAULT_REPRO_TIMEOUT_SECONDS


@dataclass(frozen=True)
class ReproResult:
    """Structured outcome of an isolated support repro run."""

    outcome: str  # "fix_verified" | "fix_failed" | "reproduced" | "not_reproduced" | "error" | "skipped"
    reproduced: bool = False
    fix_tested: bool = False
    fix_verified: bool = False
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    fix_exit_code: int | None = None
    fix_stdout: str = ""
    fix_stderr: str = ""
    duration_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    backend: str = "subprocess"  # "render" | "subprocess"
    sandbox_id: str = ""
    plan: str = ""
    litellm_version: str = "latest"
    estimated_cost_usd: float = 0.0
    error: str = ""
    mock_requests_repro: tuple[dict[str, Any], ...] = ()
    mock_requests_fix: tuple[dict[str, Any], ...] = ()

    def to_tool_output(self) -> dict[str, Any]:
        """Compact, redacted JSON payload returned to the support reasoning model."""
        out: dict[str, Any] = {
            "outcome": self.outcome,
            "reproduced": self.reproduced,
            "fix_tested": self.fix_tested,
            "fix_verified": self.fix_verified,
            "backend": self.backend,
            "litellm_version": self.litellm_version,
            "duration_seconds": round(self.duration_seconds, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "repro": {
                "exit_code": self.exit_code,
                "stdout": redact(self.stdout)[:_MAX_OUTPUT_CHARS],
                "stderr": redact(self.stderr)[:_MAX_OUTPUT_CHARS],
                "mock_requests": list(self.mock_requests_repro[:10]),
            },
        }
        if self.fix_tested:
            out["fix"] = {
                "exit_code": self.fix_exit_code,
                "stdout": redact(self.fix_stdout)[:_MAX_OUTPUT_CHARS],
                "stderr": redact(self.fix_stderr)[:_MAX_OUTPUT_CHARS],
                "mock_requests": list(self.mock_requests_fix[:10]),
            }
        if self.error:
            out["error"] = redact(self.error)[:400]
        return out


def should_offer_repro(question: str) -> bool:
    """True when a support question includes a concrete error, stack trace, or config/code snippet."""
    text = (question or "").strip()
    if len(text) < 20:
        return False
    return any(pattern.search(text) is not None for pattern in _REPRO_ELIGIBLE_PATTERNS)


def sanitize_litellm_version(version: str | None) -> str:
    """Validate a PEP 440-like litellm version string; return ``'latest'`` if unset or unsafe."""
    raw = str(version or "").strip()
    if not raw or raw.lower() == "latest":
        return "latest"
    if raw.lower().startswith("litellm=="):
        raw = raw[len("litellm=="):].strip()
    if raw.lower().startswith("v"):
        raw = raw[1:].strip()
    if _SAFE_VERSION_RE.fullmatch(raw):
        return raw
    return "latest"


def extract_reported_litellm_version(question: str) -> str:
    """Extract a user-reported LiteLLM version from a support message, else ``'latest'``."""
    text = question or ""
    found: list[str] = []
    for pattern in _VERSION_EXTRACTION_PATTERNS:
        for match in pattern.finditer(text):
            ver = sanitize_litellm_version(match.group(1))
            if ver != "latest":
                found.append(ver)
    return found[-1] if found else "latest"


def validate_repro_script(code: str) -> tuple[bool, str]:
    """Static safety check on agent-generated repro/fix Python scripts."""
    src = (code or "").strip()
    if not src:
        return False, "script is empty"
    if len(src) > _MAX_SCRIPT_CHARS:
        return False, f"script exceeds {_MAX_SCRIPT_CHARS} character limit"
    for pattern in _REAL_SECRET_PATTERNS:
        if pattern.search(src):
            return False, "script appears to contain a real API key or secret token"
    lowered = src.lower()
    for host in _REAL_PROVIDER_HOSTS:
        if host in lowered:
            return False, f"script references real provider endpoint {host!r}; use MOCK_SERVER_URL instead"
    for snippet in _FORBIDDEN_SCRIPT_SNIPPETS:
        if snippet in lowered:
            return False, f"script references forbidden path {snippet!r}"
    for secret_name in _FORBIDDEN_SCRIPT_ENV_NAMES:
        if secret_name in src:
            return False, f"script references forbidden secret env var {secret_name!r}"
    try:
        ast.parse(src)
    except SyntaxError as error:
        return False, f"script has invalid Python syntax: {error.msg} (line {error.lineno})"
    return True, ""


def build_scrubbed_env(
    *,
    home_dir: str,
    pythonpath: str,
    mock_base_url: str,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a strict allowlist-only environment with zero host secrets."""
    py_bin_dir = str(Path(sys.executable).resolve().parent)
    safe_path_parts = [py_bin_dir, "/usr/local/bin", "/usr/bin", "/bin"]
    safe_path = ":".join(dict.fromkeys(p for p in safe_path_parts if p))

    env: dict[str, str] = {
        "PATH": safe_path,
        "HOME": home_dir,
        "TMPDIR": home_dir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": pythonpath,
        "LITELLM_TELEMETRY": "False",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_CACHE_DIR": "1",
        "MOCK_SERVER_URL": mock_base_url,
        "MOCK_OPENAI_API_BASE": f"{mock_base_url}/openai/v1",
        "MOCK_GEMINI_API_BASE": f"{mock_base_url}/gemini",
        "MOCK_ANTHROPIC_API_BASE": f"{mock_base_url}/anthropic",
    }
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)

    for key in list(env):
        upper = key.upper()
        if any(bad in upper for bad in _FORBIDDEN_ENV_SUBSTRINGS):
            raise RuntimeError(f"Refusing to pass secret env var into repro sandbox: {key}")
    return env


def build_network_guard_sitecustomize(allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")) -> str:
    """Return ``sitecustomize.py`` restricting outbound sockets to ``allowed_hosts``."""
    hosts_literal = json.dumps(sorted(set(h.lower() for h in allowed_hosts)))
    return f'''"""Sandbox network guard injected via PYTHONPATH sitecustomize."""
import ipaddress
import socket

_ALLOWED_HOSTS = set({hosts_literal})
_ALLOWED_IPS = {{"127.0.0.1", "::1", "0.0.0.0"}}
_ORIG_GETADDRINFO = socket.getaddrinfo
_ORIG_CREATE_CONN = socket.create_connection
_ORIG_CONNECT = socket.socket.connect
_ORIG_CONNECT_EX = socket.socket.connect_ex


def _is_loopback_ip(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_allowed(host) -> bool:
    if host is None or host == "":
        return True
    text = str(host).strip().lower()
    if text in _ALLOWED_HOSTS or text in _ALLOWED_IPS or _is_loopback_ip(text):
        return True
    return False


def _guarded_getaddrinfo(host, port, *args, **kwargs):
    if not _host_allowed(host):
        raise PermissionError(f"Repro sandbox blocks outbound network access to {{host!r}}; use MOCK_SERVER_URL")
    results = _ORIG_GETADDRINFO(host, port, *args, **kwargs)
    for item in results:
        sockaddr = item[4]
        if isinstance(sockaddr, tuple) and sockaddr:
            _ALLOWED_IPS.add(str(sockaddr[0]).lower())
    return results


def _check_address(address) -> None:
    if isinstance(address, tuple) and address:
        host = address[0]
        if not _host_allowed(host):
            raise PermissionError(f"Repro sandbox blocks outbound network access to {{host!r}}; use MOCK_SERVER_URL")


def _guarded_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _check_address(address)
    return _ORIG_CONNECT(self, address)


def _guarded_connect_ex(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _check_address(address)
    return _ORIG_CONNECT_EX(self, address)


def _guarded_create_connection(address, *args, **kwargs):
    _check_address(address)
    return _ORIG_CREATE_CONN(address, *args, **kwargs)


socket.getaddrinfo = _guarded_getaddrinfo
socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
socket.create_connection = _guarded_create_connection
'''


def _read_proc_rss_mb(pid: int) -> float:
    """Read current VmRSS in MiB from ``/proc/<pid>/status`` on Linux, else 0.0."""
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024.0
    return 0.0


def _read_proc_tree_rss_mb(root_pid: int) -> float:
    """Sum VmRSS of ``root_pid`` and any direct children on Linux."""
    total = _read_proc_rss_mb(root_pid)
    try:
        children_path = Path(f"/proc/{root_pid}/task/{root_pid}/children")
        if children_path.exists():
            for raw in children_path.read_text(encoding="utf-8", errors="replace").split():
                if raw.isdigit():
                    total += _read_proc_rss_mb(int(raw))
    except OSError:
        pass
    return total


def _make_preexec_limits(*, cpu_seconds: int, memory_mb: int, fsize_mb: int = 32) -> Any:
    def _apply() -> None:
        os.setsid()
        if resource is None:
            return
        cpu = max(5, int(cpu_seconds))
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        except (OSError, ValueError):
            pass
        # Cap file writes (default 32 MiB for user scripts; larger only for pip install) and open descriptors (256).
        fsize_bytes = max(1, int(fsize_mb)) * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        except (OSError, ValueError):
            pass
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(256, hard) if hard > 0 else 256
            if soft == resource.RLIM_INFINITY or soft > target:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, min(hard, max(target, 256)) if hard > 0 else target))
        except (OSError, ValueError):
            pass
        # Apply a conservative RLIMIT_AS ceiling (virtual address space >= 3x RSS cap
        # so shared libraries / OpenSSL / Rust arenas still map while runaway virtual
        # allocations fail immediately; strict RSS cap is enforced by the live VmRSS monitor).
        vsz_bytes = max(int(memory_mb) * 3, 768) * 1024 * 1024
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard == resource.RLIM_INFINITY or vsz_bytes < hard:
                resource.setrlimit(resource.RLIMIT_AS, (vsz_bytes, vsz_bytes))
        except (OSError, ValueError):
            pass

    return _apply


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _run_bounded_subprocess(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_seconds: float,
    memory_limit_mb: int,
    cpu_seconds: int,
    fsize_mb: int = 32,
) -> tuple[int | None, str, str, float, bool, bool]:
    """Execute one bounded child command.

    Returns ``(exit_code, stdout, stderr, peak_rss_mb, timed_out, oom_killed)``.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_make_preexec_limits(
            cpu_seconds=cpu_seconds,
            memory_mb=memory_limit_mb,
            fsize_mb=fsize_mb,
        ),
    )

    peak_rss = [0.0]
    oom_killed = [False]
    stop_monitor = threading.Event()

    def _monitor_rss() -> None:
        while not stop_monitor.is_set() and proc.poll() is None:
            rss = _read_proc_tree_rss_mb(proc.pid)
            if rss > peak_rss[0]:
                peak_rss[0] = rss
            if memory_limit_mb > 0 and rss > float(memory_limit_mb):
                oom_killed[0] = True
                _kill_process_group(proc)
                break
            stop_monitor.wait(0.05)

    mon = threading.Thread(target=_monitor_rss, name="aria-repro-rss-monitor", daemon=True)
    mon.start()
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=max(1.0, float(timeout_seconds)))
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        stdout, stderr = proc.communicate()
    finally:
        stop_monitor.set()
        mon.join(timeout=1.0)

    # Fallback peak RSS snapshot if the process finished faster than the first poll tick.
    if peak_rss[0] <= 0.0 and resource is not None:
        try:
            ru = resource.getrusage(resource.RUSAGE_CHILDREN)
            # On Linux ru_maxrss is in KiB.
            peak_rss[0] = round(float(ru.ru_maxrss) / 1024.0, 2)
        except Exception:
            pass

    exit_code = None if (timed_out or oom_killed[0]) else proc.returncode
    return exit_code, stdout or "", stderr or "", round(peak_rss[0], 2), timed_out, oom_killed[0]


def _installed_litellm_version() -> str | None:
    try:
        return importlib.metadata.version("litellm")
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _classify_repro_outcome(
    *,
    repro_rc: int | None,
    repro_stdout: str,
    repro_stderr: str,
    repro_timed_out: bool,
    repro_oom: bool,
    expected_error: str,
    fix_tested: bool,
    fix_rc: int | None = None,
    fix_stdout: str = "",
    fix_stderr: str = "",
    fix_timed_out: bool = False,
    fix_oom: bool = False,
) -> tuple[str, bool, bool, str]:
    """Return ``(outcome, reproduced, fix_verified, error_detail)``."""
    if repro_oom:
        return "error", False, False, "repro script exceeded sandbox memory limit"
    if repro_timed_out:
        return "error", False, False, "repro script timed out"

    combined_repro = f"{repro_stdout}\n{repro_stderr}".strip()
    low_repro = combined_repro.lower()
    exp = (expected_error or "").strip().lower()
    if exp:
        reproduced = exp in low_repro
    else:
        explicit_repro = "reproduced" in low_repro and "not reproduced" not in low_repro and "could not reproduce" not in low_repro
        reproduced = (repro_rc is not None and repro_rc != 0) or explicit_repro

    if not reproduced:
        return "not_reproduced", False, False, ""

    if not fix_tested:
        return "reproduced", True, False, ""

    if fix_oom:
        return "fix_failed", True, False, "candidate fix script exceeded sandbox memory limit"
    if fix_timed_out:
        return "fix_failed", True, False, "candidate fix script timed out"

    fix_verified = fix_rc == 0 and (not exp or exp not in (fix_stderr or "").lower())
    if fix_verified:
        return "fix_verified", True, True, ""
    return "fix_failed", True, False, f"candidate fix exited with code {fix_rc}"


def _script_imports_litellm(code: str) -> bool:
    """Return True if ``code`` imports ``litellm`` (directly or via ``from litellm ...``)."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return "litellm" in (code or "")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "litellm" or alias.name.startswith("litellm."):
                    return True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "litellm" or mod.startswith("litellm."):
                return True
    return False


def _prepare_subprocess_python(
    tmp_dir: str,
    requested_version: str,
    *,
    allow_pip_install: bool,
    timeout_seconds: float,
    memory_limit_mb: int,
    needs_litellm: bool = True,
) -> tuple[str, str, str]:
    """Return ``(python_executable, effective_version, error)`` for subprocess execution.

    When ``litellm`` is already installed in the worker venv and matches ``requested_version``
    (or ``requested_version == 'latest'``), reuses the existing read-only site-packages to
    avoid burning RAM/time on a redundant ``pip install`` on a 512 MiB worker.
    """
    installed = _installed_litellm_version()
    if not allow_pip_install:
        return sys.executable, installed or requested_version, ""

    if not needs_litellm and requested_version == "latest":
        return sys.executable, installed or requested_version, ""

    if installed is not None and (requested_version == "latest" or installed == requested_version):
        return sys.executable, installed, ""

    site_dir = os.path.join(tmp_dir, "site-packages")
    pip_guard_dir = os.path.join(tmp_dir, "pip_guard")
    os.makedirs(site_dir, exist_ok=True)
    os.makedirs(pip_guard_dir, exist_ok=True)
    Path(pip_guard_dir, "sitecustomize.py").write_text(
        build_network_guard_sitecustomize(("127.0.0.1", "localhost", "::1", *REPRO_NETWORK_ALLOWLIST)),
        encoding="utf-8",
    )
    install_env = build_scrubbed_env(
        home_dir=tmp_dir,
        pythonpath=pip_guard_dir,
        mock_base_url="http://127.0.0.1:0",
    )
    pkg_spec = f"litellm=={requested_version}" if requested_version != "latest" else "litellm"
    rc, _out, err, _rss, timed_out, oom = _run_bounded_subprocess(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--no-compile",
            "--quiet",
            "--target",
            site_dir,
            pkg_spec,
        ],
        cwd=tmp_dir,
        env=install_env,
        timeout_seconds=max(30.0, timeout_seconds),
        memory_limit_mb=max(memory_limit_mb, 384),
        cpu_seconds=60,
        fsize_mb=512,
    )
    if rc != 0 or timed_out or oom:
        return sys.executable, installed or requested_version, f"pip install {pkg_spec} failed: {err[:240]}"
    return sys.executable, requested_version, ""


def run_repro_in_subprocess(
    request: ReproRequest,
    *,
    memory_limit_mb: int = DEFAULT_REPRO_MEMORY_MB,
    cpu_seconds: int = DEFAULT_REPRO_CPU_SECONDS,
    allow_pip_install: bool = False,
) -> ReproResult:
    """Run ``request`` in a locked-down local subprocess sandbox against a local mock server."""
    started = time.monotonic()
    version = sanitize_litellm_version(request.litellm_version)
    timeout_s = max(5, min(120, int(request.timeout_seconds or DEFAULT_REPRO_TIMEOUT_SECONDS)))

    ok, reason = validate_repro_script(request.repro_script)
    if not ok:
        return ReproResult(
            outcome="error",
            backend="subprocess",
            litellm_version=version,
            duration_seconds=round(time.monotonic() - started, 3),
            error=f"unsafe repro script: {reason}",
        )
    has_fix = bool((request.fix_script or "").strip())
    if has_fix:
        ok_fix, reason_fix = validate_repro_script(request.fix_script)
        if not ok_fix:
            return ReproResult(
                outcome="error",
                backend="subprocess",
                litellm_version=version,
                duration_seconds=round(time.monotonic() - started, 3),
                error=f"unsafe fix script: {reason_fix}",
            )

    mock_cfg = validate_mock_config(request.mock_config)
    with SupportMockServer(mock_cfg) as mock_server:
        with tempfile.TemporaryDirectory(prefix="aria-repro-") as tmp_dir:
            needs_litellm = _script_imports_litellm(request.repro_script) or (
                has_fix and _script_imports_litellm(request.fix_script)
            )
            py_exe, effective_version, install_err = _prepare_subprocess_python(
                tmp_dir,
                version,
                allow_pip_install=allow_pip_install,
                timeout_seconds=float(timeout_s) * 0.6,
                memory_limit_mb=memory_limit_mb,
                needs_litellm=needs_litellm,
            )
            if install_err:
                return ReproResult(
                    outcome="error",
                    backend="subprocess",
                    litellm_version=effective_version,
                    duration_seconds=round(time.monotonic() - started, 3),
                    error=install_err,
                )

            guard_dir = os.path.join(tmp_dir, "guard")
            os.makedirs(guard_dir, exist_ok=True)
            Path(guard_dir, "sitecustomize.py").write_text(
                build_network_guard_sitecustomize(("127.0.0.1", "localhost", "::1")),
                encoding="utf-8",
            )
            venv_site = os.path.join(tmp_dir, "site-packages")
            py_path = f"{guard_dir}:{venv_site}" if os.path.isdir(venv_site) else guard_dir

            repro_path = os.path.join(tmp_dir, "repro_script.py")
            Path(repro_path).write_text(request.repro_script, encoding="utf-8")

            env = build_scrubbed_env(
                home_dir=tmp_dir,
                pythonpath=py_path,
                mock_base_url=mock_server.base_url,
            )

            remaining = max(5.0, float(timeout_s) - (time.monotonic() - started))
            step_timeout = remaining / 2.0 if has_fix else remaining

            repro_rc, repro_out, repro_err, peak_rss, repro_to, repro_oom = _run_bounded_subprocess(
                [py_exe, repro_path],
                cwd=tmp_dir,
                env=env,
                timeout_seconds=step_timeout,
                memory_limit_mb=memory_limit_mb,
                cpu_seconds=cpu_seconds,
            )
            mock_reqs_repro = tuple(mock_server.recorded_requests())

            fix_rc: int | None = None
            fix_out = ""
            fix_err = ""
            fix_to = False
            fix_oom = False
            mock_reqs_fix: tuple[dict[str, Any], ...] = ()
            fix_tested = False

            if has_fix and not repro_to and not repro_oom:
                mock_server.reset()
                fix_path = os.path.join(tmp_dir, "fix_script.py")
                Path(fix_path).write_text(request.fix_script, encoding="utf-8")
                fix_budget = max(5.0, float(timeout_s) - (time.monotonic() - started))
                fix_rc, fix_out, fix_err, fix_rss, fix_to, fix_oom = _run_bounded_subprocess(
                    [py_exe, fix_path],
                    cwd=tmp_dir,
                    env=env,
                    timeout_seconds=fix_budget,
                    memory_limit_mb=memory_limit_mb,
                    cpu_seconds=cpu_seconds,
                )
                peak_rss = max(peak_rss, fix_rss)
                mock_reqs_fix = tuple(mock_server.recorded_requests())
                fix_tested = True

            outcome, reproduced, fix_verified, err_detail = _classify_repro_outcome(
                repro_rc=repro_rc,
                repro_stdout=repro_out,
                repro_stderr=repro_err,
                repro_timed_out=repro_to,
                repro_oom=repro_oom,
                expected_error=request.expected_error,
                fix_tested=fix_tested,
                fix_rc=fix_rc,
                fix_stdout=fix_out,
                fix_stderr=fix_err,
                fix_timed_out=fix_to,
                fix_oom=fix_oom,
            )
            return ReproResult(
                outcome=outcome,
                reproduced=reproduced,
                fix_tested=fix_tested,
                fix_verified=fix_verified,
                exit_code=repro_rc,
                stdout=repro_out[:_MAX_OUTPUT_CHARS],
                stderr=repro_err[:_MAX_OUTPUT_CHARS],
                fix_exit_code=fix_rc,
                fix_stdout=fix_out[:_MAX_OUTPUT_CHARS],
                fix_stderr=fix_err[:_MAX_OUTPUT_CHARS],
                duration_seconds=round(time.monotonic() - started, 3),
                peak_rss_mb=round(peak_rss, 2),
                backend="subprocess",
                litellm_version=effective_version,
                estimated_cost_usd=0.0,
                error=err_detail,
                mock_requests_repro=mock_reqs_repro,
                mock_requests_fix=mock_reqs_fix,
            )


def _load_render_sdk() -> dict[str, Any]:
    try:
        from render import RenderAsync
        from render.sandbox import (
            EgressRule,
            NetworkPolicy,
            SandboxExecExit,
            SandboxExecOutput,
        )
    except ImportError as error:
        raise RuntimeError("render Python SDK (render>=1.10) is not installed") from error
    return {
        "RenderAsync": RenderAsync,
        "EgressRule": EgressRule,
        "NetworkPolicy": NetworkPolicy,
        "SandboxExecExit": SandboxExecExit,
        "SandboxExecOutput": SandboxExecOutput,
    }


def _build_repro_network_policy(sdk: dict[str, Any] | None = None) -> Any:
    if sdk is not None and "NetworkPolicy" in sdk and "EgressRule" in sdk:
        return sdk["NetworkPolicy"](
            type="allow-list",
            rules=[sdk["EgressRule"](domain=domain) for domain in REPRO_NETWORK_ALLOWLIST],
        )
    return {
        "type": "allow-list",
        "rules": [{"domain": domain} for domain in REPRO_NETWORK_ALLOWLIST],
    }


def _build_render_guest_env() -> dict[str, str]:
    env = {
        "LITELLM_TELEMETRY": "False",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_CACHE_DIR": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in env:
        if any(bad in key.upper() for bad in _FORBIDDEN_ENV_SUBSTRINGS):
            raise RuntimeError(f"Refusing to pass secret env var into Render sandbox: {key}")
    return env


def _build_render_guest_runner_script(litellm_version: str, *, step_timeout: int, has_fix: bool) -> str:
    pkg_spec = f"litellm=={litellm_version}" if litellm_version != "latest" else "litellm"
    fix_flag = "1" if has_fix else "0"
    return f"""#!/usr/bin/env bash
set -euo pipefail

grep -qE '^127\\.0\\.0\\.1[[:space:]].*\\blocalhost\\b' /etc/hosts || echo '127.0.0.1 localhost' >> /etc/hosts

if command -v uv >/dev/null 2>&1; then
    uv venv /root/repro_venv >/dev/null 2>&1
    uv pip install --python /root/repro_venv/bin/python --quiet {pkg_spec}
else
    python3 -m venv /root/repro_venv
    /root/repro_venv/bin/pip install --no-cache-dir --quiet {pkg_spec}
fi

/root/repro_venv/bin/python /root/repro_mocks.py --port 4019 --config /root/mock_config.json > /root/mock.log 2>&1 &
MOCK_PID=$!
trap 'kill $MOCK_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:4019/health', timeout=1).read()" >/dev/null 2>&1; then
        break
    fi
    sleep 0.2
done

python3 /root/run_guest_steps.py --python /root/repro_venv/bin/python --timeout {int(step_timeout)} --has-fix {fix_flag}
"""


def _build_render_guest_steps_script() -> str:
    return """#!/usr/bin/env python3
import argparse
import json
import os
import resource
import subprocess
import urllib.request


def _fetch_mock_requests():
    try:
        with urllib.request.urlopen("http://127.0.0.1:4019/mock/requests", timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace")).get("requests", [])
    except Exception:
        return []


def _reset_mock():
    try:
        req = urllib.request.Request("http://127.0.0.1:4019/mock/reset", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=3):
            return
    except Exception:
        return


def _run_step(py_exe, script_path, timeout_s):
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": "/root",
        "TMPDIR": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": "/root/guard",
        "LITELLM_TELEMETRY": "False",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "MOCK_SERVER_URL": "http://127.0.0.1:4019",
        "MOCK_OPENAI_API_BASE": "http://127.0.0.1:4019/openai/v1",
        "MOCK_GEMINI_API_BASE": "http://127.0.0.1:4019/gemini",
        "MOCK_ANTHROPIC_API_BASE": "http://127.0.0.1:4019/anthropic",
    }
    try:
        proc = subprocess.run(
            [py_exe, script_path],
            cwd="/root",
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout[:2500], proc.stderr[:2500], False
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[:2500]
        err = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))[:2500]
        return None, out, err, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--has-fix", type=int, default=0)
    args = parser.parse_args()

    repro_rc, repro_out, repro_err, repro_to = _run_step(args.python, "/root/repro_script.py", args.timeout)
    mock_repro = _fetch_mock_requests()

    fix_tested = bool(args.has_fix) and not repro_to
    fix_rc = None
    fix_out = ""
    fix_err = ""
    fix_to = False
    mock_fix = []
    if fix_tested:
        _reset_mock()
        fix_rc, fix_out, fix_err, fix_to = _run_step(args.python, "/root/fix_script.py", args.timeout)
        mock_fix = _fetch_mock_requests()

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_rss_mb = round(float(ru.ru_maxrss) / 1024.0, 2)
    payload = {
        "repro_rc": repro_rc,
        "repro_stdout": repro_out,
        "repro_stderr": repro_err,
        "repro_timed_out": repro_to,
        "mock_requests_repro": mock_repro[:10],
        "fix_tested": fix_tested,
        "fix_rc": fix_rc,
        "fix_stdout": fix_out,
        "fix_stderr": fix_err,
        "fix_timed_out": fix_to,
        "mock_requests_fix": mock_fix[:10],
        "peak_rss_mb": peak_rss_mb,
    }
    print("REPRO_RESULT_JSON " + json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
"""


def _parse_render_result_json(text: str) -> dict[str, Any] | None:
    matches = list(_REPRO_RESULT_RE.finditer(text or ""))
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1].group(1))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_exec_output(event: object, sdk: dict[str, Any] | None) -> bool:
    cls = sdk.get("SandboxExecOutput") if sdk else None
    if cls is not None and isinstance(event, cls):
        return True
    return hasattr(event, "data") and not hasattr(event, "exit_code")


def _is_exec_exit(event: object, sdk: dict[str, Any] | None) -> bool:
    cls = sdk.get("SandboxExecExit") if sdk else None
    if cls is not None and isinstance(event, cls):
        return True
    return hasattr(event, "exit_code")


async def _exec_render_cmd(
    sandboxes: Any,
    sandbox_id: str,
    cmd: str,
    *,
    sdk: dict[str, Any] | None = None,
    timeout_seconds: float = 90.0,
) -> tuple[int | None, str]:
    async def _run() -> tuple[int | None, str]:
        chunks: list[str] = []
        exit_code: int | None = None
        async for ev in sandboxes.exec(sandbox_id, cmd):
            if _is_exec_output(ev, sdk):
                chunks.append(str(getattr(ev, "data", "")))
            elif _is_exec_exit(ev, sdk):
                exit_code = getattr(ev, "exit_code", None)
        return exit_code, "".join(chunks)

    return await asyncio.wait_for(_run(), timeout=max(5.0, float(timeout_seconds)))


async def _run_repro_render_async(
    config: object,
    request: ReproRequest,
    *,
    sandboxes_client: Any = None,
    sdk: dict[str, Any] | None = None,
) -> ReproResult:
    started = time.monotonic()
    version = sanitize_litellm_version(request.litellm_version)
    plan = str(getattr(config, "support_repro_sandbox_plan", DEFAULT_REPRO_PLAN) or DEFAULT_REPRO_PLAN)
    total_timeout = max(30, min(180, int(request.timeout_seconds or DEFAULT_REPRO_TIMEOUT_SECONDS)))

    ok, reason = validate_repro_script(request.repro_script)
    if not ok:
        return ReproResult(
            outcome="error",
            backend="render",
            plan=plan,
            litellm_version=version,
            duration_seconds=round(time.monotonic() - started, 3),
            error=f"unsafe repro script: {reason}",
        )
    has_fix = bool((request.fix_script or "").strip())
    if has_fix:
        ok_fix, reason_fix = validate_repro_script(request.fix_script)
        if not ok_fix:
            return ReproResult(
                outcome="error",
                backend="render",
                plan=plan,
                litellm_version=version,
                duration_seconds=round(time.monotonic() - started, 3),
                error=f"unsafe fix script: {reason_fix}",
            )

    if sandboxes_client is None:
        sdk = _load_render_sdk()
        render_cls = sdk["RenderAsync"]
        api_key = str(getattr(config, "render_api_key", "") or os.environ.get("RENDER_API_KEY", "")).strip()
        workspace_id = str(getattr(config, "render_workspace_id", "") or os.environ.get("RENDER_WORKSPACE_ID", "")).strip()
        kwargs: dict[str, object] = {}
        if api_key and not os.environ.get("RENDER_API_KEY"):
            kwargs["token"] = api_key
        if workspace_id and not os.environ.get("RENDER_WORKSPACE_ID"):
            kwargs["owner_id"] = workspace_id
        try:
            client = render_cls(**kwargs) if kwargs else render_cls()
        except TypeError:
            client = render_cls()
        sandboxes = client.sandboxes
    else:
        sandboxes = sandboxes_client

    policy = _build_repro_network_policy(sdk)
    guest_env = _build_render_guest_env()
    mock_cfg = validate_mock_config(request.mock_config)
    sandbox_id = ""

    try:
        sbx = await sandboxes.create(
            name=f"aria-repro-{uuid.uuid4().hex[:8]}",
            plan=plan,
            timeout_seconds=total_timeout + 60,
            idle_timeout_seconds=total_timeout + 60,
            network_policy=policy,
            env=guest_env,
        )
        sandbox_id = str(sbx.id)
        await sandboxes.wait_until_running(sandbox_id, timeout_seconds=60)

        mocks_source = Path(__file__).with_name("repro_mocks.py").read_text(encoding="utf-8")
        step_timeout = max(15, min(60, total_timeout // 2))
        guest_files: dict[str, str] = {
            "/root/repro_mocks.py": mocks_source,
            "/root/mock_config.json": json.dumps(mock_cfg, ensure_ascii=False),
            "/root/repro_script.py": request.repro_script,
            "/root/run_guest_steps.py": _build_render_guest_steps_script(),
            "/root/run_repro.sh": _build_render_guest_runner_script(version, step_timeout=step_timeout, has_fix=has_fix),
            "/root/guard/sitecustomize.py": build_network_guard_sitecustomize(("127.0.0.1", "localhost", "::1")),
        }
        if has_fix:
            guest_files["/root/fix_script.py"] = request.fix_script

        await _exec_render_cmd(sandboxes, sandbox_id, "mkdir -p /root/guard", sdk=sdk, timeout_seconds=15.0)
        with tempfile.TemporaryDirectory(prefix="aria-render-repro-") as tmp_dir:
            for remote_path, content in guest_files.items():
                local_name = remote_path.replace("/", "_").lstrip("_")
                local_path = os.path.join(tmp_dir, local_name)
                Path(local_path).write_text(content, encoding="utf-8")
                await sandboxes.copy_to(sandbox_id, local_path, remote_path)

        code, output = await _exec_render_cmd(
            sandboxes,
            sandbox_id,
            f"timeout -k 5 {total_timeout} bash /root/run_repro.sh 2>&1",
            sdk=sdk,
            timeout_seconds=float(total_timeout) + 15.0,
        )
        duration = round(time.monotonic() - started, 3)
        cost = estimate_sandbox_cost_usd(plan, duration)
        parsed = _parse_render_result_json(output)
        if parsed is None:
            return ReproResult(
                outcome="error",
                backend="render",
                sandbox_id=sandbox_id,
                plan=plan,
                litellm_version=version,
                exit_code=code,
                stdout=output[:_MAX_OUTPUT_CHARS],
                duration_seconds=duration,
                estimated_cost_usd=cost,
                error=f"render repro runner produced no structured output (exit {code})",
            )

        outcome, reproduced, fix_verified, err_detail = _classify_repro_outcome(
            repro_rc=parsed.get("repro_rc"),
            repro_stdout=str(parsed.get("repro_stdout") or ""),
            repro_stderr=str(parsed.get("repro_stderr") or ""),
            repro_timed_out=bool(parsed.get("repro_timed_out")),
            repro_oom=False,
            expected_error=request.expected_error,
            fix_tested=bool(parsed.get("fix_tested")),
            fix_rc=parsed.get("fix_rc"),
            fix_stdout=str(parsed.get("fix_stdout") or ""),
            fix_stderr=str(parsed.get("fix_stderr") or ""),
            fix_timed_out=bool(parsed.get("fix_timed_out")),
            fix_oom=False,
        )
        return ReproResult(
            outcome=outcome,
            reproduced=reproduced,
            fix_tested=bool(parsed.get("fix_tested")),
            fix_verified=fix_verified,
            exit_code=parsed.get("repro_rc"),
            stdout=str(parsed.get("repro_stdout") or "")[:_MAX_OUTPUT_CHARS],
            stderr=str(parsed.get("repro_stderr") or "")[:_MAX_OUTPUT_CHARS],
            fix_exit_code=parsed.get("fix_rc"),
            fix_stdout=str(parsed.get("fix_stdout") or "")[:_MAX_OUTPUT_CHARS],
            fix_stderr=str(parsed.get("fix_stderr") or "")[:_MAX_OUTPUT_CHARS],
            duration_seconds=duration,
            peak_rss_mb=float(parsed.get("peak_rss_mb") or 0.0),
            backend="render",
            sandbox_id=sandbox_id,
            plan=plan,
            litellm_version=version,
            estimated_cost_usd=cost,
            error=err_detail,
            mock_requests_repro=tuple(parsed.get("mock_requests_repro") or ()),
            mock_requests_fix=tuple(parsed.get("mock_requests_fix") or ()),
        )
    except Exception as error:
        duration = round(time.monotonic() - started, 3)
        cost = estimate_sandbox_cost_usd(plan, duration) if sandbox_id else 0.0
        logging.warning("Render support repro sandbox failed: %s", error)
        return ReproResult(
            outcome="error",
            backend="render",
            sandbox_id=sandbox_id,
            plan=plan,
            litellm_version=version,
            duration_seconds=duration,
            estimated_cost_usd=cost,
            error=f"{type(error).__name__}: {redact(str(error))[:200]}",
        )
    finally:
        if sandbox_id:
            try:
                await asyncio.wait_for(sandboxes.terminate(sandbox_id), timeout=20.0)
            except Exception as cleanup_error:
                logging.warning("Support repro sandbox cleanup unconfirmed for %s: %s", sandbox_id, cleanup_error)


def resolve_repro_backend(config: object, *, has_mock_render_client: bool = False) -> tuple[str, str]:
    """Return ``(backend, reason)`` choosing Render Sandboxes first when configured."""
    global _FALLBACK_WARNED
    pref = str(getattr(config, "support_repro_backend", "auto") or "auto").strip().lower()
    api_key = str(getattr(config, "render_api_key", "") or "").strip()

    if pref == "subprocess":
        return "subprocess", "configured_subprocess"
    if pref == "render":
        if api_key or has_mock_render_client:
            return "render", "configured_render"
        return "unavailable", "SUPPORT_REPRO_BACKEND=render requires RENDER_API_KEY"

    # auto: prefer Render Sandboxes whenever RENDER_API_KEY is available.
    if api_key or has_mock_render_client:
        if not has_mock_render_client:
            import importlib.util
            if importlib.util.find_spec("render") is None:
                if not _FALLBACK_WARNED:
                    _FALLBACK_WARNED = True
                    logging.warning("RENDER_API_KEY is set but render SDK is not installed; using subprocess repro sandbox")
                return "subprocess", "render_sdk_missing"
        return "render", "auto_render"

    if not _FALLBACK_WARNED:
        _FALLBACK_WARNED = True
        logging.info("Support repro using locked-down subprocess sandbox (set RENDER_API_KEY to offload to Render Sandboxes)")
    return "subprocess", "auto_subprocess"


def run_support_repro(
    config: object,
    request: ReproRequest,
    *,
    attempt: int = 1,
    sandboxes_client: Any = None,
    sdk: dict[str, Any] | None = None,
    limiter: ReproConcurrencyLimiter | None = None,
    acquire_timeout: float = 15.0,
    allow_pip_install: bool | None = None,
) -> ReproResult:
    """Run one support repro with concurrency cap (max 1), Lens tracing, cost tracking, and logging."""
    sem = limiter or _REPRO_LIMITER
    version = sanitize_litellm_version(request.litellm_version)
    backend, backend_reason = resolve_repro_backend(config, has_mock_render_client=(sandboxes_client is not None))

    if backend == "unavailable":
        return ReproResult(
            outcome="skipped",
            backend="render",
            litellm_version=version,
            error=backend_reason,
        )

    if not sem.acquire(timeout=acquire_timeout):
        return ReproResult(
            outcome="skipped",
            backend=backend,
            litellm_version=version,
            error="repro sandbox busy (max 1 concurrent repro)",
        )

    try:
        timeout_s = int(
            request.timeout_seconds
            or getattr(config, "support_repro_timeout_seconds", DEFAULT_REPRO_TIMEOUT_SECONDS)
            or DEFAULT_REPRO_TIMEOUT_SECONDS
        )
        memory_mb = int(
            getattr(config, "support_repro_memory_mb", DEFAULT_REPRO_MEMORY_MB)
            or DEFAULT_REPRO_MEMORY_MB
        )
        bounded_request = ReproRequest(
            repro_script=request.repro_script,
            fix_script=request.fix_script,
            mock_config=request.mock_config,
            litellm_version=version,
            expected_error=request.expected_error,
            timeout_seconds=max(5, min(120, timeout_s)),
        )

        with child_span(
            "support_repro",
            kind=OPENINFERENCE_SPAN_KIND_TOOL,
            input_value={
                "attempt": int(attempt),
                "backend": backend,
                "litellm_version": version,
                "has_fix_script": bool((bounded_request.fix_script or "").strip()),
                "expected_error": (bounded_request.expected_error or "")[:200],
            },
            attributes={
                "tool.name": "run_support_repro",
                "support.repro.attempt": int(attempt),
                "support.repro.backend": backend,
                "support.repro.backend_reason": backend_reason,
                "support.repro.litellm_version": version,
            },
        ) as span:
            if backend == "render":
                result = run_coro_sync(
                    _run_repro_render_async(
                        config,
                        bounded_request,
                        sandboxes_client=sandboxes_client,
                        sdk=sdk,
                    ),
                    timeout=float(bounded_request.timeout_seconds) + 90.0,
                )
            else:
                effective_pip = True if allow_pip_install is None else bool(allow_pip_install)
                result = run_repro_in_subprocess(
                    bounded_request,
                    memory_limit_mb=memory_mb,
                    cpu_seconds=min(DEFAULT_REPRO_CPU_SECONDS, bounded_request.timeout_seconds),
                    allow_pip_install=effective_pip,
                )

            tracker = active_cost_tracker()
            if tracker is not None:
                tracker.record_sandbox(
                    result.plan or "local-subprocess",
                    result.duration_seconds,
                    cost_usd=result.estimated_cost_usd,
                )

            span_attrs: dict[str, object] = {
                "support.repro.backend": result.backend,
                "support.repro.outcome": result.outcome,
                "support.repro.reproduced": result.reproduced,
                "support.repro.fix_tested": result.fix_tested,
                "support.repro.fix_verified": result.fix_verified,
                "support.repro.duration_seconds": result.duration_seconds,
                "support.repro.peak_rss_mb": result.peak_rss_mb,
                "support.repro.cost_usd": result.estimated_cost_usd,
                "support.repro.litellm_version": result.litellm_version,
            }
            if result.exit_code is not None:
                span_attrs["support.repro.exit_code"] = int(result.exit_code)
            if result.sandbox_id:
                span_attrs["support.repro.sandbox_id"] = result.sandbox_id
            if result.plan:
                span_attrs["support.repro.plan"] = result.plan
            if result.error:
                span_attrs["support.repro.error"] = redact(result.error)[:200]
            span.set_attributes(span_attrs)
            span.set_output(result.to_tool_output())

            agent_handle = current_agent_span()
            if agent_handle.active:
                agent_handle.set_attributes(span_attrs)

            log_decision(
                "support_repro_completed",
                "Support repro attempt=%d backend=%s outcome=%s reproduced=%s fix_verified=%s duration=%.2fs peak_rss_mb=%.1f cost_usd=%.6f",
                int(attempt),
                result.backend,
                result.outcome,
                result.reproduced,
                result.fix_verified,
                result.duration_seconds,
                result.peak_rss_mb,
                result.estimated_cost_usd,
                attributes=span_attrs,
            )
            return result
    finally:
        sem.release()


__all__ = [
    "DEFAULT_REPRO_CPU_SECONDS",
    "DEFAULT_REPRO_MAX_RUNS",
    "DEFAULT_REPRO_MEMORY_MB",
    "DEFAULT_REPRO_PLAN",
    "DEFAULT_REPRO_TIMEOUT_SECONDS",
    "DEFAULT_SUPPORT_MAX_COST_USD",
    "REPRO_NETWORK_ALLOWLIST",
    "ReproConcurrencyLimiter",
    "ReproRequest",
    "ReproResult",
    "build_network_guard_sitecustomize",
    "build_scrubbed_env",
    "extract_reported_litellm_version",
    "resolve_repro_backend",
    "run_repro_in_subprocess",
    "run_support_repro",
    "sanitize_litellm_version",
    "should_offer_repro",
    "validate_repro_script",
]
