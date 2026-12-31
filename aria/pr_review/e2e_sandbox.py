"""Render Sandboxes E2E PR testing runner, snapshot builder, and orphan sweeper.

Lazy-imports ``render`` inside runtime paths so offline stdlib-only unit tests
never require the Render SDK installed. Never passes ``RENDER_API_KEY``,
``RENDER_WORKSPACE_ID``, or real provider API keys into any sandbox.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import json
import logging
import os
import re
import shlex
import tempfile
import threading
import time
import uuid

from aria.core.async_loop import run_coro_sync
from aria.core.schedule import UTC, iso, parse_time
from aria.core.tracing import (
    AGENT_PR_REVIEW,
    OPENINFERENCE_SPAN_KIND_TOOL,
    agent_span,
    child_span,
    current_agent_span,
    detached_trace_context,
    discord_source_url,
    log_decision,
    make_run_session_id,
)
from aria.pr_review.e2e_guest import (
    E2E_NETWORK_ALLOWLIST,
    GUEST_ENV,
    build_boot_proxy_script,
    build_checkout_pr_script,
    build_config_yaml,
    build_control_script,
    build_fake_openai_server_script,
    build_install_script,
    build_requests_test_script,
    build_targeted_pytest_script,
)
from aria.pr_review.e2e_judge import (
    E2EDecision,
    extract_changed_litellm_modules,
    extract_touched_unit_tests,
    judge_e2e_need,
    normalize_file_list,
)
from aria.pr_review.e2e_report import (
    E2ECheckResult,
    E2EControlResult,
    E2ERunReport,
    E2ETestEvidence,
    estimate_sandbox_cost_usd,
    sanitize_sandbox_text,
    update_review_comment_with_e2e,
)
from aria.pr_review.review_llm import active_cost_tracker, cost_tracking_scope

_PHASE_RE = re.compile(r"^PHASE\s+(\S+)\s+([\d.]+)", re.M)
_RESULTS_RE = re.compile(r"^RESULTS_JSON\s+(.*)$", re.M)
_TARGETED_TESTS_RE = re.compile(r"^TARGETED_TESTS_JSON\s+(.*)$", re.M)
_BASE_SHA_RE = re.compile(r"^BASE_SHA\s+([0-9a-f]{7,40})\b", re.M)
_CONTROL_APPLY_FAIL_RE = re.compile(r"^CONTROL_APPLY_FAILED\s*(.*)$", re.M)
_PYTEST_SUMMARY_RE = re.compile(r"\b(\d+\s+(?:passed|failed|error|errors|skipped|xfailed))\b", re.I)
_PYTEST_FAILED_LINE_RE = re.compile(r"^(?:FAILED|ERROR)\s+(tests/[^\s]+)")

_FORBIDDEN_ENV_SUBSTRINGS: tuple[str, ...] = (
    "RENDER_API_KEY",
    "RENDER_WORKSPACE_ID",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_API_KEY",
    "COHERE_API_KEY",
    "AWS_SECRET",
    "GITHUB_TOKEN",
    "GITHUB_ACTOR_TOKEN",
    "DISCORD_BOT_TOKEN",
    "LENS_TRACING_KEY",
    "LENS_ADMIN_TOKEN",
)

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_SANDBOX_IDS: set[str] = set()
_MISSING_KEY_WARNED = False

_CONCURRENCY_LOCK = threading.Lock()
_CONCURRENCY_LIMITER: SandboxConcurrencyLimiter | None = None
_NIGHTLY_THREAD_LOCK = threading.Lock()
_NIGHTLY_INFLIGHT = False


class SandboxConcurrencyLimiter:
    """Thread-safe semaphore bounding concurrent Render sandboxes (default max 2)."""

    def __init__(self, max_concurrent: int = 2) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self._sem = threading.BoundedSemaphore(self.max_concurrent)

    def acquire(self, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._sem.acquire()
        return self._sem.acquire(timeout=max(0.0, float(timeout)))

    def release(self) -> None:
        self._sem.release()


def get_concurrency_limiter(max_concurrent: int = 2) -> SandboxConcurrencyLimiter:
    global _CONCURRENCY_LIMITER
    cap = max(1, int(max_concurrent))
    with _CONCURRENCY_LOCK:
        if _CONCURRENCY_LIMITER is None or _CONCURRENCY_LIMITER.max_concurrent != cap:
            _CONCURRENCY_LIMITER = SandboxConcurrencyLimiter(cap)
        return _CONCURRENCY_LIMITER


def _reset_runtime_state_for_tests() -> None:
    """Reset module-level active sandbox and warning caches (tests only)."""
    global _CONCURRENCY_LIMITER, _MISSING_KEY_WARNED, _NIGHTLY_INFLIGHT
    with _ACTIVE_LOCK:
        _ACTIVE_SANDBOX_IDS.clear()
    with _CONCURRENCY_LOCK:
        _CONCURRENCY_LIMITER = None
    with _NIGHTLY_THREAD_LOCK:
        _NIGHTLY_INFLIGHT = False
    _MISSING_KEY_WARNED = False


def _register_active_sandbox(sandbox_id: str) -> None:
    if sandbox_id:
        with _ACTIVE_LOCK:
            _ACTIVE_SANDBOX_IDS.add(str(sandbox_id))


def _unregister_active_sandbox(sandbox_id: str) -> None:
    if sandbox_id:
        with _ACTIVE_LOCK:
            _ACTIVE_SANDBOX_IDS.discard(str(sandbox_id))


def active_sandbox_ids() -> frozenset[str]:
    with _ACTIVE_LOCK:
        return frozenset(_ACTIVE_SANDBOX_IDS)


def check_e2e_enabled(config: object) -> tuple[bool, str]:
    """Return ``(active, reason)``. Disables cleanly with a warning when RENDER_API_KEY is missing."""
    global _MISSING_KEY_WARNED
    if not bool(getattr(config, "e2e_sandbox_enabled", False)):
        return False, "E2E_SANDBOX_ENABLED is false"
    api_key = str(getattr(config, "render_api_key", "") or "").strip()
    if not api_key:
        if not _MISSING_KEY_WARNED:
            _MISSING_KEY_WARNED = True
            logging.warning(
                "E2E_SANDBOX_ENABLED=true but RENDER_API_KEY is missing; disabling E2E sandbox runs"
            )
        return False, "RENDER_API_KEY is missing"
    return True, ""


def build_safe_guest_env() -> dict[str, str]:
    """Return a copy of the strict allowlisted guest environment (never any host secrets)."""
    env = dict(GUEST_ENV)
    for key in list(env):
        upper = key.upper()
        if any(bad in upper for bad in _FORBIDDEN_ENV_SUBSTRINGS):
            raise RuntimeError(f"Refusing to pass secret env var into sandbox: {key}")
    return env


def _load_render_sdk():
    """Lazily import ``render`` SDK symbols."""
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


def _build_network_policy(sdk: dict | None = None):
    """Build the exact allow-list ``NetworkPolicy`` matching the verified PoC."""
    if sdk is not None and "NetworkPolicy" in sdk and "EgressRule" in sdk:
        return sdk["NetworkPolicy"](
            type="allow-list",
            rules=[sdk["EgressRule"](domain=domain) for domain in E2E_NETWORK_ALLOWLIST],
        )
    return {
        "type": "allow-list",
        "rules": [{"domain": domain} for domain in E2E_NETWORK_ALLOWLIST],
    }


def _create_sandboxes_client(config: object, sdk: dict):
    """Instantiate ``RenderAsync().sandboxes`` using host credentials (never passed to guest)."""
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
    return client.sandboxes


def parse_phases(text: str) -> dict[str, float]:
    return {m.group(1): float(m.group(2)) for m in _PHASE_RE.finditer(text or "")}


def parse_results_json(text: str) -> list[dict] | None:
    matches = list(_RESULTS_RE.finditer(text or ""))
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1].group(1))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, list) else None


def _is_exec_output(event: object, sdk: dict | None) -> bool:
    cls = sdk.get("SandboxExecOutput") if sdk else None
    if cls is not None and isinstance(event, cls):
        return True
    return hasattr(event, "data") and not hasattr(event, "exit_code")


def _is_exec_exit(event: object, sdk: dict | None) -> bool:
    cls = sdk.get("SandboxExecExit") if sdk else None
    if cls is not None and isinstance(event, cls):
        return True
    return hasattr(event, "exit_code")


async def _exec_with_retry(
    sandboxes,
    sandbox_id: str,
    cmd: str,
    *,
    sdk: dict | None = None,
    retries: int = 3,
    timeout_seconds: float | None = None,
) -> tuple[int | None, str]:
    """Run one short command; retry only if connection fails before any event arrives."""
    async def _attempt_once() -> tuple[int | None, str, bool]:
        out: list[str] = []
        code: int | None = None
        got = False
        async for ev in sandboxes.exec(sandbox_id, cmd):
            got = True
            if _is_exec_output(ev, sdk):
                out.append(str(getattr(ev, "data", "")))
            elif _is_exec_exit(ev, sdk):
                code = getattr(ev, "exit_code", None)
        return code, "".join(out), got

    for attempt in range(max(1, retries)):
        got = False
        try:
            coro = _attempt_once()
            code, text, got = (
                await asyncio.wait_for(coro, timeout=max(1.0, timeout_seconds))
                if timeout_seconds is not None
                else await coro
            )
            return code, text
        except Exception:
            if got or attempt == retries - 1:
                raise
            await asyncio.sleep(2.0)
    return None, ""


async def _run_detached(
    sandboxes,
    sandbox_id: str,
    cmd: str,
    name: str,
    deadline_seconds: float,
    *,
    sdk: dict | None = None,
    poll_interval: float = 10.0,
) -> tuple[int | None, str]:
    """Start ``cmd`` detached inside the guest and poll its exit-code file.

    Avoids Render SDK's ~45s silent stream drop on long builds and pytest runs.
    """
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:40] or "step"
    quoted = cmd.replace("'", "'\\''")
    start_cmd = (
        f"rm -f /root/{safe_name}.rc /root/{safe_name}.out && "
        f"setsid nohup bash -c '{quoted}; echo $? > /root/{safe_name}.rc' "
        f"> /root/{safe_name}.out 2>&1 < /dev/null & echo started"
    )
    await _exec_with_retry(sandboxes, sandbox_id, start_cmd, sdk=sdk, timeout_seconds=30.0)
    started = time.monotonic()
    interval = max(0.01, float(poll_interval))
    while (time.monotonic() - started) < max(1.0, float(deadline_seconds)):
        await asyncio.sleep(min(interval, max(0.01, deadline_seconds - (time.monotonic() - started))))
        try:
            _c, rc_text = await _exec_with_retry(
                sandboxes,
                sandbox_id,
                f"cat /root/{safe_name}.rc 2>/dev/null || echo PENDING",
                sdk=sdk,
                retries=2,
                timeout_seconds=20.0,
            )
        except Exception as error:
            logging.debug("Detached poll error for %s/%s: %s", sandbox_id, safe_name, error)
            continue
        cleaned = rc_text.strip().splitlines()[-1].strip() if rc_text.strip() else "PENDING"
        if cleaned and cleaned != "PENDING":
            try:
                rc = int(cleaned)
            except ValueError:
                rc = 1
            _, out_text = await _exec_with_retry(
                sandboxes,
                sandbox_id,
                f"tail -c 20000 /root/{safe_name}.out 2>/dev/null || true",
                sdk=sdk,
                retries=2,
                timeout_seconds=20.0,
            )
            return rc, out_text
    return None, f"deadline {int(deadline_seconds)}s exceeded"


async def _terminate_sandbox_safe(sandboxes, sandbox_id: str) -> None:
    try:
        await asyncio.wait_for(sandboxes.terminate(sandbox_id), timeout=20.0)
    except Exception as error:
        logging.warning("Sandbox cleanup unconfirmed for %s: %s", sandbox_id, error)
    finally:
        _unregister_active_sandbox(sandbox_id)


def _snapshot_is_valid(meta: dict | None, expected_name: str, now: datetime) -> bool:
    if not isinstance(meta, dict):
        return False
    if not meta.get("snapshot_id") or not meta.get("sandbox_group_id"):
        return False
    if expected_name and meta.get("name") and str(meta.get("name")) != expected_name:
        return False
    expires_raw = str(meta.get("expires_at") or "").strip()
    if expires_raw:
        try:
            expires_dt = parse_time(expires_raw)
            if expires_dt <= now + timedelta(minutes=5):
                return False
        except ValueError:
            return False
    return True


def _load_stored_snapshot(store: object | None, expected_name: str, now: datetime) -> dict | None:
    if store is None or not hasattr(store, "get_e2e_meta"):
        return None
    raw = store.get_e2e_meta("base_snapshot")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if _snapshot_is_valid(parsed, expected_name, now) else None


async def _discover_remote_snapshot(sandboxes, expected_name: str, now: datetime) -> dict | None:
    """Fall back to querying Render sandbox groups for a matching available filesystem snapshot."""
    list_groups = getattr(sandboxes, "list_groups", None)
    snapshots_api = getattr(sandboxes, "snapshots", None)
    if not callable(list_groups) or snapshots_api is None or not hasattr(snapshots_api, "list"):
        return None
    try:
        groups_resp = await list_groups()
    except Exception as error:
        logging.debug("Could not list sandbox groups for snapshot discovery: %s", error)
        return None
    groups = getattr(groups_resp, "groups", None) or []
    best: dict | None = None
    best_ts = ""
    for group in groups:
        gid = getattr(group, "id", None)
        if not gid:
            continue
        try:
            snaps_resp = await snapshots_api.list(sandbox_group_id=gid)
        except Exception:
            continue
        snaps = (
            getattr(snaps_resp, "snapshots", None)
            or getattr(snaps_resp, "items", None)
            or []
        )
        for snap in snaps:
            sname = str(getattr(snap, "name", "") or "")
            status = str(getattr(snap, "status", "") or "").lower()
            if sname != expected_name or status != "available":
                continue
            expires = getattr(snap, "expires_at", None)
            expires_iso = ""
            if isinstance(expires, datetime):
                expires_iso = iso(expires if expires.tzinfo else expires.replace(tzinfo=timezone.utc))
            elif isinstance(expires, str) and expires.strip():
                expires_iso = expires.strip()
            candidate = {
                "snapshot_id": str(getattr(snap, "id", "")),
                "sandbox_group_id": str(gid),
                "name": sname,
                "expires_at": expires_iso,
            }
            if not _snapshot_is_valid(candidate, expected_name, now):
                continue
            created = str(getattr(snap, "created_at", "") or "")
            if best is None or created >= best_ts:
                best = candidate
                best_ts = created
    return best


def _remaining_budget(deadline_mono: float, step_cap: float) -> float:
    remaining = deadline_mono - time.monotonic()
    if remaining <= 1.0:
        raise TimeoutError("sandbox 15-minute total timeout exceeded")
    return min(float(step_cap), remaining)


async def _upload_guest_files(sandboxes, sandbox_id: str, files_map: dict[str, str]) -> None:
    with tempfile.TemporaryDirectory(prefix="aria-e2e-") as tmp_dir:
        for filename, content in files_map.items():
            local_path = os.path.join(tmp_dir, filename)
            with open(local_path, "w", encoding="utf-8") as fh:
                fh.write(content)
            await sandboxes.copy_to(sandbox_id, local_path, f"/root/{filename}")


def _parse_pytest_result(
    test_files: Sequence[str],
    exit_code: int | None,
    output: str,
    seconds: float,
) -> E2ECheckResult:
    label = f"pytest ({test_files[0]})" if len(test_files) == 1 else f"pytest ({len(test_files)} files)"
    lines = [line.strip() for line in (output or "").splitlines() if line.strip()]
    summary_line = ""
    for line in reversed(lines):
        if _PYTEST_SUMMARY_RE.search(line) or "no tests ran" in line.lower():
            summary_line = line
            break
    if exit_code is None:
        return E2ECheckResult(
            name=label,
            status="fail",
            seconds=round(seconds, 1),
            reason=sanitize_sandbox_text(output or "pytest timed out", max_len=80),
        )
    if exit_code == 5 or "no tests ran" in summary_line.lower():
        return E2ECheckResult(
            name=label,
            status="skipped",
            seconds=None,
            reason="no runnable tests collected",
        )
    status = "pass" if exit_code == 0 else "fail"
    reason = sanitize_sandbox_text(summary_line or f"exit code {exit_code}", max_len=80)
    return E2ECheckResult(name=label, status=status, seconds=round(seconds, 1), reason=reason)


def _classify_control_result(
    check_name: str,
    after_status: str,
    control_rows: list[dict] | None,
    raw_output: str,
) -> E2EControlResult:
    apply_fail = _CONTROL_APPLY_FAIL_RE.search(raw_output or "")
    if apply_fail:
        return E2EControlResult(
            status="skipped",
            check_name=check_name,
            detail=sanitize_sandbox_text(apply_fail.group(1) or "diff reverse-apply failed", max_len=80),
        )
    if not control_rows:
        return E2EControlResult(
            status="skipped",
            check_name=check_name,
            detail="control run returned no structured results",
        )
    target = next((row for row in control_rows if str(row.get("check") or "") == check_name), None)
    if target is None:
        return E2EControlResult(
            status="skipped",
            check_name=check_name,
            detail=f"check {check_name} not present in control output",
        )
    before = str(target.get("status") or "fail").strip().lower()
    if before not in {"pass", "fail", "skipped"}:
        before = "fail"
    detail = sanitize_sandbox_text(target.get("detail") or "", max_len=80)
    if before == "skipped" or after_status == "skipped":
        return E2EControlResult(status="skipped", check_name=check_name, before_status=before, after_status=after_status, detail=detail)
    if before == "fail" and after_status == "pass":
        status = "verified_fix"
    elif before == "pass" and after_status == "pass":
        status = "no_regression"
    elif before == "pass" and after_status == "fail":
        status = "regression"
    else:
        status = "still_failing"
    return E2EControlResult(
        status=status,
        check_name=check_name,
        before_status=before,
        after_status=after_status,
        detail=detail,
    )


async def _run_e2e_sandbox_async(
    config: object,
    store: object | None,
    *,
    pr_number: int,
    decision: E2EDecision,
    diff_text: str = "",
    files: Sequence[str] = (),
    sandboxes_client=None,
    sdk: dict | None = None,
    poll_interval: float = 10.0,
    now: datetime | None = None,
) -> E2ERunReport:
    moment = now or datetime.now(UTC)
    plan = str(getattr(config, "e2e_sandbox_plan", "4c-8g") or "4c-8g")
    total_timeout = int(getattr(config, "e2e_sandbox_timeout_seconds", 900) or 900)
    install_timeout = int(getattr(config, "e2e_install_timeout_seconds", 600) or 600)
    boot_timeout = int(getattr(config, "e2e_boot_timeout_seconds", 120) or 120)
    requests_timeout = int(getattr(config, "e2e_requests_timeout_seconds", 120) or 120)
    tests_timeout = int(getattr(config, "e2e_tests_timeout_seconds", 300) or 300)
    snapshot_name = str(getattr(config, "e2e_snapshot_name", "aria-e2e-base-main") or "aria-e2e-base-main")
    repository = str(getattr(config, "github_repository", "BerriAI/litellm") or "BerriAI/litellm")

    if sandboxes_client is None:
        sdk = _load_render_sdk()
        sandboxes = _create_sandboxes_client(config, sdk)
    else:
        sandboxes = sandboxes_client

    policy = _build_network_policy(sdk)
    guest_env = build_safe_guest_env()
    created_ids: list[str] = []
    started_mono = time.monotonic()
    deadline_mono = started_mono + float(total_timeout)
    used_snapshot = False
    rebuilt_from_scratch = False
    sandbox_id = ""
    checks: list[E2ECheckResult] = []
    control_result: E2EControlResult | None = None
    run_error = ""

    norm_files = normalize_file_list(files)
    has_src_changes = any(path.startswith("litellm/") for path in norm_files)
    pr_check = decision.pr_check

    try:
        snapshot_meta: dict | None = None
        if not decision.needs_full_rebuild:
            snapshot_meta = _load_stored_snapshot(store, snapshot_name, moment)
            if snapshot_meta is None:
                snapshot_meta = await _discover_remote_snapshot(sandboxes, snapshot_name, moment)

        sbx = None
        if snapshot_meta is not None:
            try:
                sbx = await sandboxes.create(
                    name=f"aria-e2e-pr{pr_number}-{uuid.uuid4().hex[:6]}",
                    plan=plan,
                    snapshot_id=snapshot_meta["snapshot_id"],
                    sandbox_group_id=snapshot_meta["sandbox_group_id"],
                    timeout_seconds=total_timeout,
                    idle_timeout_seconds=total_timeout,
                    network_policy=policy,
                    env=guest_env,
                )
                created_ids.append(sbx.id)
                _register_active_sandbox(sbx.id)
                used_snapshot = True
            except Exception as error:
                logging.warning(
                    "Base snapshot restore failed for PR #%s (%s); rebuilding from scratch",
                    pr_number,
                    error,
                )
                sbx = None
                used_snapshot = False

        if sbx is None:
            rebuilt_from_scratch = True
            sbx = await sandboxes.create(
                name=f"aria-e2e-pr{pr_number}-{uuid.uuid4().hex[:6]}",
                plan=plan,
                timeout_seconds=total_timeout,
                idle_timeout_seconds=total_timeout,
                network_policy=policy,
                env=guest_env,
            )
            created_ids.append(sbx.id)
            _register_active_sandbox(sbx.id)

        sandbox_id = str(sbx.id)
        await sandboxes.wait_until_running(
            sandbox_id,
            timeout_seconds=min(180, int(_remaining_budget(deadline_mono, 180))),
        )

        # Upload scripts and mock-only config.
        guest_files: dict[str, str] = {
            "boot_proxy.sh": build_boot_proxy_script(),
            "fake_openai_server.py": build_fake_openai_server_script(),
            "config.yaml": build_config_yaml(pr_check),
            "requests_test.py": build_requests_test_script(),
        }
        if used_snapshot:
            guest_files["checkout_pr.sh"] = build_checkout_pr_script(repository, pr_number)
        else:
            guest_files["install.sh"] = build_install_script(repository, pr_number=pr_number)
        if pr_check is not None:
            guest_files["pr_check.json"] = json.dumps(pr_check.to_guest_dict(), ensure_ascii=False)
        if diff_text and diff_text.strip():
            guest_files["pr.diff"] = diff_text
        await _upload_guest_files(sandboxes, sandbox_id, guest_files)

        # Step 1: Install (full rebuild) or fast PR head checkout (snapshot restore).
        if used_snapshot:
            step_budget = _remaining_budget(deadline_mono, min(install_timeout, 120))
            code, text = await _run_detached(
                sandboxes,
                sandbox_id,
                f"timeout -k 5 {int(step_budget)} bash /root/checkout_pr.sh",
                "checkout_pr",
                step_budget,
                sdk=sdk,
                poll_interval=poll_interval,
            )
            if code != 0:
                run_error = f"pr checkout failed: {sanitize_sandbox_text(text[-400:], max_len=100)}"
                return _finalize_report(
                    pr_number, decision, checks, control_result,
                    used_snapshot=used_snapshot, rebuilt=rebuilt_from_scratch,
                    started_mono=started_mono, sandbox_id=sandbox_id, plan=plan, error=run_error,
                )
        else:
            step_budget = _remaining_budget(deadline_mono, install_timeout)
            code, text = await _run_detached(
                sandboxes,
                sandbox_id,
                f"timeout -k 5 {int(step_budget)} bash /root/install.sh",
                "install",
                step_budget,
                sdk=sdk,
                poll_interval=poll_interval,
            )
            if code != 0:
                run_error = f"install failed: {sanitize_sandbox_text(text[-400:], max_len=100)}"
                return _finalize_report(
                    pr_number, decision, checks, control_result,
                    used_snapshot=used_snapshot, rebuilt=rebuilt_from_scratch,
                    started_mono=started_mono, sandbox_id=sandbox_id, plan=plan, error=run_error,
                )

        # Step 2: Boot local fake OpenAI server + LiteLLM proxy (2-min timeout).
        step_budget = _remaining_budget(deadline_mono, boot_timeout)
        code, text = await _exec_with_retry(
            sandboxes,
            sandbox_id,
            f"timeout -k 5 {int(step_budget)} bash /root/boot_proxy.sh 2>&1",
            sdk=sdk,
            timeout_seconds=step_budget + 10.0,
        )
        if code != 0:
            run_error = f"proxy boot failed: {sanitize_sandbox_text(text[-400:], max_len=100)}"
            return _finalize_report(
                pr_number, decision, checks, control_result,
                used_snapshot=used_snapshot, rebuilt=rebuilt_from_scratch,
                started_mono=started_mono, sandbox_id=sandbox_id, plan=plan, error=run_error,
            )

        # Step 3: Standard checks + optional PR-specific check (2-min timeout).
        step_budget = _remaining_budget(deadline_mono, requests_timeout)
        code, text = await _exec_with_retry(
            sandboxes,
            sandbox_id,
            f"cd /root && timeout -k 5 {int(step_budget)} /root/venv/bin/python /root/requests_test.py 2>&1",
            sdk=sdk,
            timeout_seconds=step_budget + 10.0,
        )
        parsed_rows = parse_results_json(text)
        if parsed_rows is None:
            run_error = f"requests test output unparseable (exit {code})"
        else:
            for row in parsed_rows:
                if not isinstance(row, dict):
                    continue
                checks.append(
                    E2ECheckResult(
                        name=sanitize_sandbox_text(row.get("check") or "check", max_len=48),
                        status=str(row.get("status") or "fail"),
                        seconds=row.get("seconds") if isinstance(row.get("seconds"), (int, float)) else None,
                        reason=sanitize_sandbox_text(row.get("detail") or "", max_len=90),
                    )
                )

        # Step 4: Run unit tests touched by the PR (5-min timeout, detached).
        if decision.unit_test_files:
            step_budget = _remaining_budget(deadline_mono, tests_timeout)
            quoted_tests = " ".join(shlex.quote(path) for path in decision.unit_test_files)
            t_pytest = time.monotonic()
            pytest_cmd = (
                f"cd /root/litellm && timeout -k 5 {int(step_budget)} "
                f"/root/venv/bin/python -m pytest -q -p no:cacheprovider {quoted_tests} 2>&1"
            )
            pcode, ptext = await _run_detached(
                sandboxes,
                sandbox_id,
                pytest_cmd,
                "pytest",
                step_budget,
                sdk=sdk,
                poll_interval=poll_interval,
            )
            checks.append(
                _parse_pytest_result(
                    decision.unit_test_files,
                    pcode,
                    ptext,
                    time.monotonic() - t_pytest,
                )
            )

        # Step 5: Control run (reverse-apply PR diff, reboot proxy, re-run PR check or sanity check).
        if pr_check is not None and pr_check.requires_real_key:
            control_result = E2EControlResult(
                status="skipped",
                check_name=pr_check.name,
                detail=pr_check.skip_reason or "skipped: needs real key",
            )
        elif has_src_changes:
            target_check = pr_check.name if pr_check is not None else "chat_completions"
            control_checks = ["chat_completions"]
            if target_check not in control_checks:
                control_checks.append(target_check)
            control_script = build_control_script(
                repository,
                pr_number,
                control_checks,
                has_uploaded_diff=bool(diff_text and diff_text.strip()),
            )
            await _upload_guest_files(sandboxes, sandbox_id, {"control_revert_pr.sh": control_script})
            step_budget = _remaining_budget(deadline_mono, boot_timeout + requests_timeout)
            _ccode, ctext = await _run_detached(
                sandboxes,
                sandbox_id,
                f"timeout -k 5 {int(step_budget)} bash /root/control_revert_pr.sh",
                "control",
                step_budget,
                sdk=sdk,
                poll_interval=poll_interval,
            )
            after_row = next((c for c in checks if c.name == target_check), None)
            after_status = after_row.normalized_status() if after_row is not None else "fail"
            control_result = _classify_control_result(
                target_check,
                after_status,
                parse_results_json(ctext),
                ctext,
            )
        else:
            control_result = E2EControlResult(
                status="skipped",
                detail="no litellm/ source files for control revert",
            )

        return _finalize_report(
            pr_number, decision, checks, control_result,
            used_snapshot=used_snapshot, rebuilt=rebuilt_from_scratch,
            started_mono=started_mono, sandbox_id=sandbox_id, plan=plan, error=run_error,
        )
    except Exception as error:
        logging.warning("E2E sandbox failed for PR #%s: %s", pr_number, error)
        return _finalize_report(
            pr_number,
            decision,
            checks,
            control_result,
            used_snapshot=used_snapshot,
            rebuilt=rebuilt_from_scratch,
            started_mono=started_mono,
            sandbox_id=sandbox_id,
            plan=plan,
            error=f"{type(error).__name__}: {sanitize_sandbox_text(error, max_len=100)}",
        )
    finally:
        for sid in created_ids:
            await _terminate_sandbox_safe(sandboxes, sid)


def _finalize_report(
    pr_number: int,
    decision: E2EDecision,
    checks: Sequence[E2ECheckResult],
    control: E2EControlResult | None,
    *,
    used_snapshot: bool,
    rebuilt: bool,
    started_mono: float,
    sandbox_id: str,
    plan: str,
    error: str,
) -> E2ERunReport:
    duration = round(max(0.0, time.monotonic() - started_mono), 2)
    cost = estimate_sandbox_cost_usd(plan, duration)
    return E2ERunReport(
        pr_number=pr_number,
        decision=decision,
        checks=tuple(checks),
        control=control,
        used_snapshot=used_snapshot,
        rebuilt_from_scratch=rebuilt,
        duration_seconds=duration,
        estimated_cost_usd=cost,
        sandbox_id=sandbox_id,
        plan=plan,
        error=error,
    )


def run_e2e_sandbox(
    config: object,
    store: object | None,
    *,
    pr_number: int,
    decision: E2EDecision,
    diff_text: str = "",
    files: Sequence[str] = (),
    sandboxes_client=None,
    sdk: dict | None = None,
    poll_interval: float = 10.0,
    limiter: SandboxConcurrencyLimiter | None = None,
    acquire_timeout: float = 300.0,
    now: datetime | None = None,
) -> E2ERunReport:
    """Synchronous entry point running one PR E2E sandbox with concurrency limit, cost tracking, and Lens tracing."""
    max_conc = int(getattr(config, "e2e_max_concurrent", 2) or 2)
    sem = limiter or get_concurrency_limiter(max_conc)
    plan = str(getattr(config, "e2e_sandbox_plan", "4c-8g") or "4c-8g")

    if not sem.acquire(timeout=acquire_timeout):
        return E2ERunReport(
            pr_number=pr_number,
            decision=decision,
            plan=plan,
            error=f"concurrency limit ({sem.max_concurrent} sandboxes) busy",
        )

    try:
        with child_span(
            "e2e_sandbox",
            kind=OPENINFERENCE_SPAN_KIND_TOOL,
            input_value={
                "pr_number": int(pr_number),
                "plan": plan,
                "needs_full_rebuild": decision.needs_full_rebuild,
                "pr_check": decision.pr_check.name if decision.pr_check else None,
                "unit_tests": list(decision.unit_test_files),
            },
            attributes={
                "pr.number": int(pr_number),
                "e2e.plan": plan,
                "e2e.needs_full_rebuild": decision.needs_full_rebuild,
                "e2e.decision_reason": decision.reason,
            },
        ) as span:
            coro = _run_e2e_sandbox_async(
                config,
                store,
                pr_number=pr_number,
                decision=decision,
                diff_text=diff_text,
                files=files,
                sandboxes_client=sandboxes_client,
                sdk=sdk,
                poll_interval=poll_interval,
                now=now,
            )
            total_timeout = int(getattr(config, "e2e_sandbox_timeout_seconds", 900) or 900)
            report = run_coro_sync(coro, timeout=float(total_timeout) + 60.0)

            tracker = active_cost_tracker()
            if tracker is not None:
                tracker.record_sandbox(
                    report.plan,
                    report.duration_seconds,
                    cost_usd=report.estimated_cost_usd,
                )

            passed = sum(1 for c in report.checks if c.normalized_status() == "pass")
            failed = sum(1 for c in report.checks if c.normalized_status() == "fail")
            skipped = sum(1 for c in report.checks if c.normalized_status() == "skipped")
            span_attrs: dict[str, object] = {
                "e2e.sandbox_id": report.sandbox_id,
                "e2e.used_snapshot": report.used_snapshot,
                "e2e.rebuilt_from_scratch": report.rebuilt_from_scratch,
                "e2e.duration_seconds": report.duration_seconds,
                "e2e.cost_usd": report.estimated_cost_usd,
                "e2e.passed": passed,
                "e2e.failed": failed,
                "e2e.skipped": skipped,
                "e2e.control_status": report.control.status if report.control else "none",
            }
            if report.error:
                span_attrs["e2e.error"] = report.error[:200]
            span.set_attributes(span_attrs)
            span.set_output({
                "pr_number": int(pr_number),
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
                "used_snapshot": report.used_snapshot,
                "duration_seconds": report.duration_seconds,
                "cost_usd": report.estimated_cost_usd,
                "control": report.control.status if report.control else None,
                "error": report.error,
            })
            agent_handle = current_agent_span()
            if agent_handle.active:
                agent_update: dict[str, object] = dict(span_attrs)
                if tracker is not None:
                    agent_update.update(tracker.span_attributes())
                agent_handle.set_attributes(agent_update)
            return report
    finally:
        sem.release()


async def _build_base_snapshot_async(
    config: object,
    store: object | None,
    *,
    sandboxes_client=None,
    sdk: dict | None = None,
    poll_interval: float = 10.0,
    now: datetime | None = None,
) -> dict:
    moment = now or datetime.now(UTC)
    plan = str(getattr(config, "e2e_sandbox_plan", "4c-8g") or "4c-8g")
    total_timeout = max(900, int(getattr(config, "e2e_sandbox_timeout_seconds", 900) or 900))
    install_timeout = int(getattr(config, "e2e_install_timeout_seconds", 600) or 600)
    snapshot_name = str(getattr(config, "e2e_snapshot_name", "aria-e2e-base-main") or "aria-e2e-base-main")
    snapshot_ttl = int(getattr(config, "e2e_snapshot_ttl_seconds", 604800) or 604800)
    repository = str(getattr(config, "github_repository", "BerriAI/litellm") or "BerriAI/litellm")

    if sandboxes_client is None:
        sdk = _load_render_sdk()
        sandboxes = _create_sandboxes_client(config, sdk)
    else:
        sandboxes = sandboxes_client

    policy = _build_network_policy(sdk)
    guest_env = build_safe_guest_env()
    created_ids: list[str] = []
    previous_meta = _load_stored_snapshot(store, snapshot_name, moment)

    try:
        sbx = await sandboxes.create(
            name=f"aria-e2e-base-{moment.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}",
            plan=plan,
            timeout_seconds=total_timeout,
            idle_timeout_seconds=total_timeout,
            network_policy=policy,
            env=guest_env,
        )
        created_ids.append(sbx.id)
        _register_active_sandbox(sbx.id)

        await sandboxes.wait_until_running(sbx.id, timeout_seconds=180)
        await _upload_guest_files(
            sandboxes,
            sbx.id,
            {"install.sh": build_install_script(repository, pr_number=None)},
        )
        code, text = await _run_detached(
            sandboxes,
            sbx.id,
            f"timeout -k 5 {install_timeout} bash /root/install.sh",
            "base_install",
            float(install_timeout),
            sdk=sdk,
            poll_interval=poll_interval,
        )
        if code != 0:
            raise RuntimeError(f"Base snapshot install failed (rc={code}): {sanitize_sandbox_text(text[-400:], max_len=160)}")

        sha_match = _BASE_SHA_RE.search(text or "")
        commit_sha = sha_match.group(1) if sha_match else ""
        snap = await sandboxes.snapshots.create(
            sbx.id,
            kind="filesystem",
            name=snapshot_name,
            ttl_seconds=snapshot_ttl,
            wait=True,
        )
        expires = getattr(snap, "expires_at", None)
        if isinstance(expires, datetime):
            expires_iso = iso(expires if expires.tzinfo else expires.replace(tzinfo=timezone.utc))
        elif isinstance(expires, str) and expires.strip():
            expires_iso = expires.strip()
        else:
            expires_iso = iso(moment + timedelta(seconds=snapshot_ttl))

        meta = {
            "snapshot_id": str(snap.id),
            "sandbox_group_id": str(getattr(snap, "sandbox_group_id", None) or getattr(sbx, "sandbox_group_id", "")),
            "name": snapshot_name,
            "commit_sha": commit_sha,
            "created_at": iso(moment),
            "expires_at": expires_iso,
            "status": str(getattr(snap, "status", "available")),
        }
        if store is not None and hasattr(store, "set_e2e_meta"):
            store.set_e2e_meta("base_snapshot", json.dumps(meta), iso(moment))
            store.set_e2e_meta("last_snapshot_date", moment.date().isoformat(), iso(moment))

        if previous_meta and previous_meta.get("snapshot_id") and previous_meta["snapshot_id"] != meta["snapshot_id"]:
            try:
                await sandboxes.snapshots.delete(
                    sandbox_group_id=previous_meta["sandbox_group_id"],
                    snapshot_id=previous_meta["snapshot_id"],
                )
            except Exception as error:
                logging.debug("Could not delete superseded base snapshot %s: %s", previous_meta["snapshot_id"], error)

        return meta
    finally:
        for sid in created_ids:
            await _terminate_sandbox_safe(sandboxes, sid)


def build_base_snapshot(
    config: object,
    store: object | None,
    *,
    sandboxes_client=None,
    sdk: dict | None = None,
    poll_interval: float = 10.0,
    now: datetime | None = None,
) -> dict:
    """Build ``BerriAI/litellm`` main in a sandbox and save a reusable filesystem snapshot."""
    active, reason = check_e2e_enabled(config)
    if not active and sandboxes_client is None:
        raise RuntimeError(f"E2E sandbox is disabled: {reason}")
    total_timeout = max(900, int(getattr(config, "e2e_sandbox_timeout_seconds", 900) or 900))
    return run_coro_sync(
        _build_base_snapshot_async(
            config,
            store,
            sandboxes_client=sandboxes_client,
            sdk=sdk,
            poll_interval=poll_interval,
            now=now,
        ),
        timeout=float(total_timeout) + 120.0,
    )


def _is_nightly_snapshot_due(config: object, store: object, now: datetime) -> bool:
    today = now.astimezone(UTC).date().isoformat()
    if hasattr(store, "get_e2e_meta") and store.get_e2e_meta("last_snapshot_date") == today:
        return False
    clock = str(getattr(config, "e2e_snapshot_time", "04:00") or "04:00")
    try:
        hour, minute = map(int, clock.split(":"))
    except ValueError:
        hour, minute = 4, 0
    due_at = now.astimezone(UTC).replace(hour=hour, minute=minute, second=0, microsecond=0)
    return now.astimezone(UTC) >= due_at


def run_nightly_snapshot_if_due(
    config: object,
    store: object,
    *,
    now: datetime | None = None,
    background: bool = True,
    sandboxes_client=None,
) -> bool:
    """Trigger the nightly ``main`` base filesystem snapshot if due today (UTC)."""
    global _NIGHTLY_INFLIGHT
    active, _reason = check_e2e_enabled(config)
    if not active and sandboxes_client is None:
        return False
    moment = now or datetime.now(UTC)
    if not _is_nightly_snapshot_due(config, store, moment):
        return False
    with _NIGHTLY_THREAD_LOCK:
        if _NIGHTLY_INFLIGHT:
            return False
        _NIGHTLY_INFLIGHT = True

    owner = f"e2e-nightly-{uuid.uuid4().hex[:8]}"
    lease_acquired = True
    if hasattr(store, "acquire_lease"):
        lease_acquired = store.acquire_lease("e2e_nightly_snapshot", owner, ttl_seconds=1800, now=moment)
    if not lease_acquired:
        with _NIGHTLY_THREAD_LOCK:
            _NIGHTLY_INFLIGHT = False
        return False

    def _job() -> None:
        global _NIGHTLY_INFLIGHT
        try:
            meta = build_base_snapshot(config, store, sandboxes_client=sandboxes_client, now=moment)
            logging.info(
                "Nightly E2E base snapshot built: id=%s sha=%s expires=%s",
                meta.get("snapshot_id"),
                meta.get("commit_sha"),
                meta.get("expires_at"),
            )
        except Exception:
            logging.exception("Nightly E2E base snapshot build failed")
        finally:
            if hasattr(store, "release_lease"):
                try:
                    store.release_lease("e2e_nightly_snapshot", owner)
                except Exception:
                    pass
            with _NIGHTLY_THREAD_LOCK:
                _NIGHTLY_INFLIGHT = False

    if background:
        threading.Thread(target=_job, name="e2e-nightly-snapshot", daemon=True).start()
    else:
        _job()
    return True


async def _sweep_leftover_sandboxes_async(
    config: object,
    *,
    sandboxes_client=None,
    sdk: dict | None = None,
    min_age_seconds: int | None = None,
    now: datetime | None = None,
) -> dict:
    moment = now or datetime.now(UTC)
    grace = (
        int(min_age_seconds)
        if min_age_seconds is not None
        else int(getattr(config, "e2e_sandbox_timeout_seconds", 900) or 900)
    )
    if sandboxes_client is None:
        sdk = _load_render_sdk()
        sandboxes = _create_sandboxes_client(config, sdk)
    else:
        sandboxes = sandboxes_client

    active_ids = active_sandbox_ids()
    listed = await sandboxes.list(limit=100)
    items = getattr(listed, "sandboxes", None) or []
    terminated: list[str] = []
    skipped_active: list[str] = []
    errors: list[str] = []

    for sbx in items:
        sid = str(getattr(sbx, "id", "") or "")
        sname = str(getattr(sbx, "name", "") or "")
        status = str(getattr(sbx, "status", "") or "").lower()
        if not sid or not sname.startswith("aria-e2e-"):
            continue
        if "terminat" in status:
            continue
        if sid in active_ids:
            skipped_active.append(sid)
            continue
        created_raw = getattr(sbx, "created_at", None)
        if created_raw is not None and grace > 0:
            try:
                created_dt = (
                    created_raw.astimezone(UTC)
                    if isinstance(created_raw, datetime) and created_raw.tzinfo is not None
                    else (
                        created_raw.replace(tzinfo=UTC)
                        if isinstance(created_raw, datetime)
                        else parse_time(str(created_raw))
                    )
                )
                if (moment - created_dt).total_seconds() < grace:
                    skipped_active.append(sid)
                    continue
            except ValueError:
                pass
        try:
            await asyncio.wait_for(sandboxes.terminate(sid), timeout=20.0)
            terminated.append(sid)
        except Exception as error:
            errors.append(f"{sid}: {type(error).__name__}: {error}")

    if terminated:
        logging.info("E2E hourly sweep terminated %d leftover sandbox(es): %s", len(terminated), ", ".join(terminated))
    return {
        "scanned": len(items),
        "terminated": terminated,
        "skipped_active": skipped_active,
        "errors": errors,
    }


def sweep_leftover_sandboxes(
    config: object,
    *,
    sandboxes_client=None,
    min_age_seconds: int | None = None,
    now: datetime | None = None,
) -> dict:
    """Terminate leftover non-terminated ``aria-e2e-*`` sandboxes."""
    active, _reason = check_e2e_enabled(config)
    if not active and sandboxes_client is None:
        return {"scanned": 0, "terminated": [], "skipped_active": [], "errors": []}
    return run_coro_sync(
        _sweep_leftover_sandboxes_async(
            config,
            sandboxes_client=sandboxes_client,
            min_age_seconds=min_age_seconds,
            now=now,
        ),
        timeout=60.0,
    )


def maybe_run_e2e_after_review(
    config: object,
    store: object | None,
    *,
    pr_number: int,
    thread_id: str,
    review_message_id: str,
    title: str = "",
    body: str = "",
    diff: str = "",
    files: Sequence[object] | None = None,
    draft: bool = False,
    merged: bool = False,
    state: str = "open",
    verdict: str = "",
    existing_content: str | None = None,
    background: bool = True,
    complete_fn: Callable[[str, list[dict]], str] | None = None,
    sandboxes_client=None,
    fetch_fn: Callable[[str, str, str], dict] | None = None,
    edit_fn: Callable[..., dict] | None = None,
    poll_interval: float = 10.0,
) -> E2ERunReport | None:
    """Judge whether a reviewed PR needs an E2E sandbox run, execute it, and edit the existing review comment.

    Never posts a second Discord message. Returns the ``E2ERunReport`` synchronously when
    skipped or when ``background=False``; returns a preliminary report (with the judge
    decision) immediately when the sandbox run is spawned in a background thread.
    """
    active, _reason = check_e2e_enabled(config)
    if not active:
        return None
    if not thread_id or not review_message_id:
        return None
    if bool(getattr(config, "review_dry_run", False)):
        return None

    norm_files = normalize_file_list(files)
    decision = judge_e2e_need(
        config,
        pr_number=pr_number,
        title=title,
        body=body,
        diff=diff,
        files=norm_files,
        draft=draft,
        merged=merged,
        state=state,
        verdict=verdict,
        complete_fn=complete_fn,
    )

    plan = str(getattr(config, "e2e_sandbox_plan", "4c-8g") or "4c-8g")
    token = str(getattr(config, "discord_token", "") or "")

    if not decision.should_run:
        report = E2ERunReport(pr_number=pr_number, decision=decision, plan=plan)
        try:
            update_review_comment_with_e2e(
                thread_id,
                review_message_id,
                token,
                report,
                existing_content=existing_content,
                fetch_fn=fetch_fn,
                edit_fn=edit_fn,
            )
        except Exception:
            logging.exception("Could not update review comment with E2E skip note for #%s", pr_number)
        return report

    def _execute_and_edit(*, in_background: bool) -> E2ERunReport:
        repo = str(getattr(config, "github_repository", "BerriAI/litellm") or "BerriAI/litellm")

        def _inner() -> E2ERunReport:
            rep = run_e2e_sandbox(
                config,
                store,
                pr_number=pr_number,
                decision=decision,
                diff_text=diff,
                files=norm_files,
                sandboxes_client=sandboxes_client,
                poll_interval=poll_interval,
            )
            try:
                update_review_comment_with_e2e(
                    thread_id,
                    review_message_id,
                    token,
                    rep,
                    existing_content=None if in_background else existing_content,
                    fetch_fn=fetch_fn,
                    edit_fn=edit_fn,
                )
            except Exception:
                logging.exception("Could not edit review comment %s with E2E results for #%s", review_message_id, pr_number)
            log_decision(
                "e2e_completed",
                "E2E sandbox finished for #%s: passed=%d failed=%d skipped=%d cost_usd=%.6f duration=%.1fs",
                pr_number,
                sum(1 for c in rep.checks if c.normalized_status() == "pass"),
                sum(1 for c in rep.checks if c.normalized_status() == "fail"),
                sum(1 for c in rep.checks if c.normalized_status() == "skipped"),
                rep.estimated_cost_usd,
                rep.duration_seconds,
                attributes={
                    "pr.number": int(pr_number),
                    "e2e.sandbox_id": rep.sandbox_id,
                    "e2e.cost_usd": rep.estimated_cost_usd,
                    "e2e.duration_seconds": rep.duration_seconds,
                },
            )
            return rep

        if not in_background:
            return _inner()

        with detached_trace_context():
            with agent_span(
                AGENT_PR_REVIEW,
                session_id=make_run_session_id(f"{AGENT_PR_REVIEW}:e2e", f"{repo}#{pr_number}"),
                input_value={
                    "repository": repo,
                    "pr_number": int(pr_number),
                    "thread_id": str(thread_id),
                    "review_message_id": str(review_message_id),
                    "decision_reason": decision.reason,
                },
                attributes={
                    "pr.repository": repo,
                    "pr.number": int(pr_number),
                    "discord.thread_id": str(thread_id),
                    "review.posted_message_id": str(review_message_id),
                    "review.mode": "e2e_sandbox",
                },
                source_type="discord",
                source_url=discord_source_url(getattr(config, "discord_guild_id", None), thread_id, review_message_id),
                source_title=f"PR #{pr_number} E2E sandbox",
                metadata={"repository": repo, "pr_numbers": [int(pr_number)], "thread_id": str(thread_id)},
                tags=[f"pr:{int(pr_number)}", "mode:e2e_sandbox"],
            ) as span:
                with cost_tracking_scope(float(getattr(config, "review_max_cost_usd", 1.0) or 0.0)) as tracker:
                    rep = _inner()
                    if tracker.sandbox_runs > 0 or tracker.llm_calls > 0:
                        span.set_attributes(tracker.span_attributes())
                    return rep

    if background:
        threading.Thread(
            target=lambda: _execute_and_edit(in_background=True),
            name=f"e2e-pr-{pr_number}",
            daemon=True,
        ).start()
        return E2ERunReport(pr_number=pr_number, decision=decision, plan=plan)

    return _execute_and_edit(in_background=False)


def parse_targeted_tests_json(text: str) -> dict[str, tuple[str, ...]]:
    """Extract ``TARGETED_TESTS_JSON`` emitted by the guest targeted test runner."""
    matches = _TARGETED_TESTS_RE.findall(text or "")
    if not matches:
        return {"touched": (), "module_matched": (), "selected": ()}
    try:
        parsed = json.loads(matches[-1])
    except json.JSONDecodeError:
        return {"touched": (), "module_matched": (), "selected": ()}
    if not isinstance(parsed, dict):
        return {"touched": (), "module_matched": (), "selected": ()}
    return {
        "touched": tuple(str(p) for p in (parsed.get("touched") or ()) if str(p).strip()),
        "module_matched": tuple(str(p) for p in (parsed.get("module_matched") or ()) if str(p).strip()),
        "selected": tuple(str(p) for p in (parsed.get("selected") or ()) if str(p).strip()),
    }


def parse_pytest_failure_evidence(
    output: str,
    *,
    touched_tests: Sequence[str] = (),
    max_output_chars: int = 1500,
) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
    """Parse summary line, failed test node IDs, failed touched test IDs, and bounded sanitized failure output."""
    from aria.pr_review.review_agent import redact
    from aria.pr_review.reviews import discord_safe

    raw_lines = (output or "").splitlines()
    summary_line = ""
    for line in reversed(raw_lines):
        stripped = line.strip()
        if stripped and (_PYTEST_SUMMARY_RE.search(stripped) or "no tests ran" in stripped.lower()):
            summary_line = stripped
            break

    failed_ids: list[str] = []
    for line in raw_lines:
        m = _PYTEST_FAILED_LINE_RE.match(line.strip())
        if m:
            node_id = m.group(1).strip()
            if node_id and node_id not in failed_ids:
                failed_ids.append(node_id)

    touched_set = {str(p).strip() for p in touched_tests if str(p).strip()}
    failed_touched = [
        node for node in failed_ids if node.split("::", 1)[0] in touched_set
    ]

    # Prefer the FAILURES/ERRORS section or tail of pytest output, sanitized & redacted.
    excerpt_lines: list[str] = []
    in_failures = False
    for line in raw_lines:
        if line.startswith("TARGETED_TESTS_JSON "):
            continue
        if "FAILURES" in line or "ERRORS" in line or line.startswith(("FAILED ", "ERROR ", "E   ")):
            in_failures = True
        if in_failures:
            excerpt_lines.append(line)
    if not excerpt_lines:
        excerpt_lines = [ln for ln in raw_lines if not ln.startswith("TARGETED_TESTS_JSON ")][-40:]
    raw_excerpt = "\n".join(excerpt_lines).strip()
    clean_excerpt = redact(discord_safe(raw_excerpt))
    if len(clean_excerpt) > max_output_chars:
        clean_excerpt = clean_excerpt[-max_output_chars:]

    return (
        sanitize_sandbox_text(summary_line, max_len=140),
        tuple(failed_ids[:15]),
        tuple(failed_touched[:15]),
        clean_excerpt,
    )


async def _run_targeted_pr_tests_async(
    config: object,
    store: object | None,
    *,
    pr_number: int,
    touched_tests: tuple[str, ...],
    changed_modules: tuple[str, ...],
    timeout_seconds: int,
    sandboxes_client=None,
    sdk: dict | None = None,
    poll_interval: float = 5.0,
    now: datetime | None = None,
) -> E2ETestEvidence:
    moment = now or datetime.now(UTC)
    plan = str(getattr(config, "e2e_sandbox_plan", "4c-8g") or "4c-8g")
    snapshot_name = str(getattr(config, "e2e_snapshot_name", "aria-e2e-base-main") or "aria-e2e-base-main")
    repository = str(getattr(config, "github_repository", "BerriAI/litellm") or "BerriAI/litellm")

    if sandboxes_client is None:
        sdk = _load_render_sdk()
        sandboxes = _create_sandboxes_client(config, sdk)
    else:
        sandboxes = sandboxes_client

    policy = _build_network_policy(sdk)
    guest_env = build_safe_guest_env()
    created_ids: list[str] = []
    started_mono = time.monotonic()
    deadline_mono = started_mono + float(timeout_seconds)

    def _cost() -> tuple[float, float]:
        dur = round(max(0.0, time.monotonic() - started_mono), 2)
        return dur, estimate_sandbox_cost_usd(plan, dur)

    try:
        snapshot_meta = _load_stored_snapshot(store, snapshot_name, moment)
        if snapshot_meta is None:
            snapshot_meta = await _discover_remote_snapshot(sandboxes, snapshot_name, moment)
        if snapshot_meta is None:
            dur, cost = _cost()
            return E2ETestEvidence(
                status="unavailable",
                touched_tests=touched_tests,
                duration_seconds=dur,
                estimated_cost_usd=cost,
                error="no base snapshot available for fast in-review test execution",
            )

        sbx = await sandboxes.create(
            name=f"aria-e2e-test-pr{pr_number}-{uuid.uuid4().hex[:6]}",
            plan=plan,
            snapshot_id=snapshot_meta["snapshot_id"],
            sandbox_group_id=snapshot_meta["sandbox_group_id"],
            timeout_seconds=timeout_seconds,
            idle_timeout_seconds=timeout_seconds,
            network_policy=policy,
            env=guest_env,
        )
        created_ids.append(sbx.id)
        _register_active_sandbox(sbx.id)
        sandbox_id = str(sbx.id)

        wait_budget = int(_remaining_budget(deadline_mono, min(90, timeout_seconds)))
        await sandboxes.wait_until_running(sandbox_id, timeout_seconds=wait_budget)

        guest_files = {
            "checkout_pr.sh": build_checkout_pr_script(repository, pr_number),
            "run_targeted_tests.py": build_targeted_pytest_script(touched_tests, changed_modules, max_files=8),
        }
        await _upload_guest_files(sandboxes, sandbox_id, guest_files)

        checkout_budget = _remaining_budget(deadline_mono, min(60, timeout_seconds))
        code, text = await _run_detached(
            sandboxes,
            sandbox_id,
            f"timeout -k 5 {int(checkout_budget)} bash /root/checkout_pr.sh",
            "checkout_pr",
            checkout_budget,
            sdk=sdk,
            poll_interval=poll_interval,
        )
        if code is None:
            dur, cost = _cost()
            return E2ETestEvidence(
                status="timeout",
                touched_tests=touched_tests,
                duration_seconds=dur,
                estimated_cost_usd=cost,
                error="pr checkout timed out",
            )
        if code != 0:
            dur, cost = _cost()
            return E2ETestEvidence(
                status="unavailable",
                touched_tests=touched_tests,
                duration_seconds=dur,
                estimated_cost_usd=cost,
                error=f"pr checkout failed: {sanitize_sandbox_text(text[-300:], max_len=100)}",
            )

        pytest_budget = _remaining_budget(deadline_mono, timeout_seconds)
        pcode, ptext = await _run_detached(
            sandboxes,
            sandbox_id,
            f"timeout -k 5 {int(pytest_budget)} /root/venv/bin/python /root/run_targeted_tests.py 2>&1",
            "pytest",
            pytest_budget,
            sdk=sdk,
            poll_interval=poll_interval,
        )
        dur, cost = _cost()
        discovered = parse_targeted_tests_json(ptext)
        ran_touched = discovered["touched"] or touched_tests
        ran_module = discovered["module_matched"]
        ran_selected = discovered["selected"] or ran_touched

        if pcode is None:
            return E2ETestEvidence(
                status="timeout",
                touched_tests=ran_touched,
                module_tests=ran_module,
                selected_tests=ran_selected,
                duration_seconds=dur,
                estimated_cost_usd=cost,
                error="targeted pytest run timed out",
            )
        if pcode == 5 or not ran_selected:
            return E2ETestEvidence(
                status="skipped",
                touched_tests=ran_touched,
                module_tests=ran_module,
                selected_tests=ran_selected,
                summary="no targeted unit tests collected",
                duration_seconds=dur,
                estimated_cost_usd=cost,
            )

        summary, failed_ids, failed_touched, failure_excerpt = parse_pytest_failure_evidence(
            ptext,
            touched_tests=ran_touched,
        )
        if pcode == 0:
            return E2ETestEvidence(
                status="passed",
                touched_tests=ran_touched,
                module_tests=ran_module,
                selected_tests=ran_selected,
                summary=summary or "passed",
                duration_seconds=dur,
                estimated_cost_usd=cost,
            )

        # If pytest exited non-zero without a parsed FAILED line, still record touched failure if only touched tests ran.
        if not failed_touched and ran_touched and not ran_module:
            failed_touched = ran_touched
        return E2ETestEvidence(
            status="failed",
            touched_tests=ran_touched,
            module_tests=ran_module,
            selected_tests=ran_selected,
            failed_tests=failed_ids or ran_selected[:3],
            failed_touched_tests=failed_touched,
            summary=summary or f"pytest exited with code {pcode}",
            failure_output=failure_excerpt,
            duration_seconds=dur,
            estimated_cost_usd=cost,
        )
    except TimeoutError:
        dur, cost = _cost()
        return E2ETestEvidence(
            status="timeout",
            touched_tests=touched_tests,
            duration_seconds=dur,
            estimated_cost_usd=cost,
            error="sandbox test execution timed out",
        )
    except Exception as error:
        dur, cost = _cost()
        logging.warning("In-review targeted E2E test sandbox unavailable for #%s: %s", pr_number, sanitize_sandbox_text(error, max_len=120))
        return E2ETestEvidence(
            status="unavailable",
            touched_tests=touched_tests,
            duration_seconds=dur,
            estimated_cost_usd=cost,
            error=f"{type(error).__name__}: {sanitize_sandbox_text(error, max_len=100)}",
        )
    finally:
        for sid in created_ids:
            await _terminate_sandbox_safe(sandboxes, sid)


def run_targeted_pr_tests_for_review(
    config: object,
    store: object | None,
    *,
    pr_number: int,
    files: Sequence[object] = (),
    timeout_seconds: int | None = None,
    sandboxes_client=None,
    sdk: dict | None = None,
    poll_interval: float = 5.0,
    limiter: SandboxConcurrencyLimiter | None = None,
    now: datetime | None = None,
) -> E2ETestEvidence:
    """Run targeted unit tests (PR-touched tests + tests for changed litellm modules) for in-review evidence.

    Always degrades cleanly (status ``disabled`` / ``skipped`` / ``unavailable`` / ``timeout``)
    and never raises or blocks beyond the configured cap.
    """
    active, reason = check_e2e_enabled(config)
    if not active and sandboxes_client is None:
        return E2ETestEvidence(status="disabled", error=reason)

    norm_files = normalize_file_list(files)
    touched_tests = extract_touched_unit_tests(norm_files, limit=8)
    changed_modules = extract_changed_litellm_modules(norm_files, limit=12)
    repo = str(getattr(config, "github_repository", "") or "").lower()
    if not touched_tests and not changed_modules:
        return E2ETestEvidence(status="skipped", summary="no litellm modules or unit tests touched")
    if "litellm" not in repo and not changed_modules and not any(p.startswith("tests/") for p in norm_files):
        return E2ETestEvidence(status="skipped", summary="not a litellm PR")

    cap = int(
        timeout_seconds
        if timeout_seconds is not None
        else (getattr(config, "e2e_review_timeout_seconds", 180) or 180)
    )
    cap = max(15, min(600, cap))
    max_conc = int(getattr(config, "e2e_max_concurrent", 2) or 2)
    sem = limiter or get_concurrency_limiter(max_conc)
    if not sem.acquire(timeout=min(10.0, cap * 0.2)):
        return E2ETestEvidence(
            status="unavailable",
            touched_tests=touched_tests,
            error=f"concurrency limit ({sem.max_concurrent} sandboxes) busy",
        )

    try:
        coro = _run_targeted_pr_tests_async(
            config,
            store,
            pr_number=pr_number,
            touched_tests=touched_tests,
            changed_modules=changed_modules,
            timeout_seconds=cap,
            sandboxes_client=sandboxes_client,
            sdk=sdk,
            poll_interval=poll_interval,
            now=now,
        )
        evidence = run_coro_sync(coro, timeout=float(cap) + 15.0)
        tracker = active_cost_tracker()
        if tracker is not None and evidence.duration_seconds > 0:
            plan = str(getattr(config, "e2e_sandbox_plan", "4c-8g") or "4c-8g")
            tracker.record_sandbox(plan, evidence.duration_seconds, cost_usd=evidence.estimated_cost_usd)
        return evidence
    except TimeoutError:
        return E2ETestEvidence(
            status="timeout",
            touched_tests=touched_tests,
            error="targeted test run exceeded review time cap",
        )
    except Exception as error:
        logging.warning("In-review targeted E2E tests failed for #%s: %s", pr_number, sanitize_sandbox_text(error, max_len=120))
        return E2ETestEvidence(
            status="unavailable",
            touched_tests=touched_tests,
            error=f"{type(error).__name__}: {sanitize_sandbox_text(error, max_len=100)}",
        )
    finally:
        sem.release()


__all__ = [
    "SandboxConcurrencyLimiter",
    "active_sandbox_ids",
    "build_base_snapshot",
    "build_safe_guest_env",
    "check_e2e_enabled",
    "get_concurrency_limiter",
    "maybe_run_e2e_after_review",
    "parse_phases",
    "parse_pytest_failure_evidence",
    "parse_results_json",
    "parse_targeted_tests_json",
    "run_e2e_sandbox",
    "run_nightly_snapshot_if_due",
    "run_targeted_pr_tests_for_review",
    "sweep_leftover_sandboxes",
]
