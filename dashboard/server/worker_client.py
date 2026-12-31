"""HTTP client for reading and updating Todo state from the worker's internal API.

Pure stdlib only so offline tests run with zero third-party packages.
All credentials stay server-side and are redacted from any error messages.
"""

from __future__ import annotations

import errno
import json
import os
import re
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from aria.pr_review.reviews import discord_safe, redact_secrets

DEFAULT_WORKER_API_TIMEOUT_SECONDS = 8.0
DEFAULT_WORKER_RESTARTING_RETRY_AFTER = 10
MAX_RESPONSE_BYTES = 2_000_000
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_USER_AGENT = "aria-dashboard-worker-client"
_UNSET = object()

_DNS_REASON_MARKERS = (
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname",
    "getaddrinfo failed",
    "no address associated with hostname",
)
_REFUSED_REASON_MARKERS = (
    "connection refused",
    "econnrefused",
)
_TIMEOUT_REASON_MARKERS = (
    "timed out",
    "connect timeout",
    "connection timed out",
)
_UNREACHABLE_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EHOSTUNREACH", None),
        getattr(errno, "ENETUNREACH", None),
    )
    if code is not None
)


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise RuntimeError("Worker API redirects are disabled")


_DEFAULT_OPENER = build_opener(ProxyHandler({}), _NoRedirects()).open


class WorkerApiConfigError(ValueError):
    """Raised when WORKER_API_URL / INTERNAL_API_TOKEN configuration is invalid."""


class WorkerApiError(RuntimeError):
    """Raised when the worker internal API is unreachable or returns an error."""

    status: str = "error"


class WorkerRestartingError(WorkerApiError):
    """Raised when the worker API appears to be restarting (DNS/connect failure)."""

    status: str = "worker_restarting"

    def __init__(
        self,
        message: str = "Worker API is restarting.",
        *,
        retry_after: int = DEFAULT_WORKER_RESTARTING_RETRY_AFTER,
        reason_code: str = "connect_failed",
    ) -> None:
        super().__init__(_sanitize_error(message) or "Worker API is restarting.")
        self.retry_after = max(1, int(retry_after))
        self.reason_code = reason_code

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "retry_after": self.retry_after,
        }


def classify_worker_restarting_error(err: BaseException) -> str | None:
    """Return a safe reason code when ``err`` indicates the worker is restarting.

    Classifies DNS resolution failures, connection refused, and connect timeouts
    as restarting conditions, distinct from HTTP auth errors or 5xx responses.
    """
    if isinstance(err, HTTPError):
        return None

    queue: list[object] = [err]
    seen: set[int] = set()
    while queue:
        current = queue.pop(0)
        if current is None:
            continue
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        if isinstance(current, HTTPError):
            return None
        if isinstance(current, socket.gaierror):
            return "dns_error"
        if isinstance(current, ConnectionRefusedError):
            return "connection_refused"
        if isinstance(current, (TimeoutError, socket.timeout)):
            return "connect_timeout"
        if isinstance(current, OSError):
            err_no = getattr(current, "errno", None)
            if err_no == getattr(errno, "ECONNREFUSED", None):
                return "connection_refused"
            if err_no == getattr(errno, "ETIMEDOUT", None):
                return "connect_timeout"
            if err_no in _UNREACHABLE_ERRNOS:
                return "network_unreachable"
        if isinstance(current, str):
            lower = current.lower()
            if any(marker in lower for marker in _DNS_REASON_MARKERS):
                return "dns_error"
            if any(marker in lower for marker in _REFUSED_REASON_MARKERS):
                return "connection_refused"
            if any(marker in lower for marker in _TIMEOUT_REASON_MARKERS):
                return "connect_timeout"

        if isinstance(current, URLError):
            queue.append(current.reason)
        if isinstance(current, BaseException):
            if current.__cause__ is not None:
                queue.append(current.__cause__)
            if current.__context__ is not None and not current.__suppress_context__:
                queue.append(current.__context__)

    return None


@dataclass(frozen=True)
class WorkerApiSettings:
    base_url: str
    token: str = field(repr=False)
    timeout_seconds: float = DEFAULT_WORKER_API_TIMEOUT_SECONDS


def valid_worker_api_url(raw_url: str) -> str:
    """Validate ``WORKER_API_URL`` (http or https, hostname required, no credentials)."""
    url = (raw_url or "").strip().rstrip("/")
    if not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
        return ""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        return ""
    if not parts.hostname or parts.username or parts.password:
        return ""
    if parts.query or parts.fragment:
        return ""
    try:
        _ = parts.port
    except ValueError:
        return ""
    return url


def load_worker_api_settings(env: Mapping[str, str]) -> WorkerApiSettings | None:
    """Return settings when ``WORKER_API_URL`` is configured, else ``None``.

    When ``WORKER_API_URL`` is set, both a valid URL and ``INTERNAL_API_TOKEN``
    are required; otherwise raises ``WorkerApiConfigError`` so the Todo tab can
    display a clear configuration error instead of silently falling back.
    """
    raw_url = (env.get("WORKER_API_URL") or "").strip()
    if not raw_url:
        return None
    base_url = valid_worker_api_url(raw_url)
    if not base_url:
        raise WorkerApiConfigError("WORKER_API_URL must be a valid http(s) URL (for example http://lol-xxxx:10000).")
    token = (env.get("INTERNAL_API_TOKEN") or "").strip()
    if not token or any(ch.isspace() for ch in token):
        raise WorkerApiConfigError("WORKER_API_URL is set, but INTERNAL_API_TOKEN is missing or invalid.")
    return WorkerApiSettings(base_url=base_url, token=token)


def _sanitize_error(text: str, *, secret: str = "") -> str:
    cleaned = redact_secrets(str(text or ""))
    if secret and len(secret) >= 4 and secret in cleaned:
        cleaned = cleaned.replace(secret, "[redacted]")
    for env_name in ("INTERNAL_API_TOKEN", "LENS_ADMIN_TOKEN", "DASHBOARD_PASSWORD"):
        val = (os.environ.get(env_name) or "").strip()
        if len(val) >= 6 and val in cleaned:
            cleaned = cleaned.replace(val, "[redacted]")
    cleaned = discord_safe(cleaned)
    return " ".join(cleaned.split())[:240]


def _extract_error_detail(body: bytes) -> str:
    if not body:
        return ""
    try:
        parsed = json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        return ""
    if isinstance(parsed, Mapping):
        for key in ("error", "detail"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


class WorkerApiClient:
    """Client for the worker's authenticated internal Todo/claims HTTP API."""

    def __init__(
        self,
        settings: WorkerApiSettings,
        *,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings
        self._opener = opener or _DEFAULT_OPENER

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.settings.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.settings.token}",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, headers=headers, method=method)
        effective_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None and timeout_seconds > 0
            else self.settings.timeout_seconds
        )
        try:
            response = self._opener(request, timeout=effective_timeout)
        except HTTPError as err:
            raw_err = b""
            try:
                raw_err = err.read(4096)
            except Exception:
                raw_err = b""
            detail = _sanitize_error(_extract_error_detail(raw_err), secret=self.settings.token)
            if err.code == 400:
                raise ValueError(detail or "Invalid request rejected by worker API.") from err
            if err.code == 401:
                raise WorkerApiError("Worker API rejected INTERNAL_API_TOKEN (HTTP 401).") from err
            suffix = f": {detail}" if detail else ""
            raise WorkerApiError(f"Worker API returned HTTP {err.code}{suffix}") from err
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            reason_code = classify_worker_restarting_error(err)
            if reason_code is not None:
                raise WorkerRestartingError(
                    retry_after=DEFAULT_WORKER_RESTARTING_RETRY_AFTER,
                    reason_code=reason_code,
                ) from err
            reason = getattr(err, "reason", err)
            cleaned = _sanitize_error(str(reason), secret=self.settings.token)
            raise WorkerApiError(f"Could not reach worker API ({cleaned or 'connection failed'}).") from err

        try:
            with response:
                status = getattr(response, "status", None) or response.getcode()
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            reason = getattr(err, "reason", err)
            cleaned = _sanitize_error(str(reason), secret=self.settings.token)
            raise WorkerApiError(f"Could not reach worker API ({cleaned or 'connection failed'}).") from err

        if len(raw) > MAX_RESPONSE_BYTES:
            raise WorkerApiError("Worker API response exceeded size limit.")
        if status != 200:
            raise WorkerApiError(f"Worker API returned HTTP {status}.")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as err:
            raise WorkerApiError("Worker API returned invalid JSON.") from err
        if not isinstance(decoded, dict):
            raise WorkerApiError("Worker API returned an unexpected payload.")
        return decoded

    def fetch_pr_queue(self, repository: str, *, limit: int = 500) -> dict[str, Any]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        path = f"/internal/pr-queue?repo={quote(repo, safe='')}&limit={int(limit)}"
        payload = self._request_json("GET", path)
        if not isinstance(payload.get("items"), list):
            raise WorkerApiError("Worker API returned a malformed PR queue payload.")
        return payload

    def fetch_claims(self, repository: str, *, limit: int = 500) -> list[dict[str, Any]]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        path = f"/internal/claims?repo={quote(repo, safe='')}&limit={int(limit)}"
        payload = self._request_json("GET", path)
        claims = payload.get("claims")
        if not isinstance(claims, list):
            raise WorkerApiError("Worker API returned a malformed claims payload.")
        return [dict(item) for item in claims if isinstance(item, Mapping)]

    @staticmethod
    def _extract_optional_queue(payload: Mapping[str, Any]) -> dict[str, Any] | None:
        queue = payload.get("queue")
        if isinstance(queue, Mapping) and isinstance(queue.get("items"), list):
            return dict(queue)
        return None

    def _claim_pr_request(
        self,
        repository: str,
        number: int,
        claimed_by: str,
        claimed_at: str,
        *,
        include_queue: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError("Pull request number is required.")
        suffix = "?include_queue=1" if include_queue else ""
        payload = self._request_json(
            "PUT",
            f"/internal/claims/{number}{suffix}",
            payload={
                "repo": repo,
                "claimed_by": claimed_by,
                "claimed_at": claimed_at,
            },
        )
        claim = payload.get("claim")
        if not isinstance(claim, Mapping):
            raise WorkerApiError("Worker API returned a malformed claim response.")
        return dict(claim), self._extract_optional_queue(payload)

    def claim_pr(
        self,
        repository: str,
        number: int,
        claimed_by: str,
        claimed_at: str,
    ) -> dict[str, Any]:
        claim, _queue = self._claim_pr_request(
            repository, number, claimed_by, claimed_at, include_queue=False
        )
        return claim

    def claim_pr_and_queue(
        self,
        repository: str,
        number: int,
        claimed_by: str,
        claimed_at: str,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        return self._claim_pr_request(
            repository, number, claimed_by, claimed_at, include_queue=True
        )

    def _release_pr_claim_request(
        self,
        repository: str,
        number: int,
        *,
        include_queue: bool = False,
    ) -> tuple[bool, dict[str, Any] | None]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError("Pull request number is required.")
        suffix = "&include_queue=1" if include_queue else ""
        payload = self._request_json(
            "DELETE",
            f"/internal/claims/{number}?repo={quote(repo, safe='')}{suffix}",
        )
        return bool(payload.get("released")), self._extract_optional_queue(payload)

    def release_pr_claim(self, repository: str, number: int) -> bool:
        released, _queue = self._release_pr_claim_request(repository, number, include_queue=False)
        return released

    def release_pr_claim_and_queue(
        self, repository: str, number: int
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._release_pr_claim_request(repository, number, include_queue=True)

    def _update_todo_card_request(
        self,
        repository: str,
        number: int,
        *,
        stage: object = _UNSET,
        claimed_by: object = _UNSET,
        maintainer: object = _UNSET,
        notes: object = _UNSET,
        updated_at: str = "",
        include_queue: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError("Pull request number is required.")
        body: dict[str, Any] = {"repo": repo}
        if stage is not _UNSET:
            body["stage"] = stage
        if claimed_by is not _UNSET:
            body["claimed_by"] = claimed_by
        if maintainer is not _UNSET:
            body["maintainer"] = maintainer
        if notes is not _UNSET:
            body["notes"] = notes
        if updated_at:
            body["updated_at"] = updated_at
        suffix = "?include_queue=1" if include_queue else ""
        payload = self._request_json(
            "PUT",
            f"/internal/todo/cards/{number}{suffix}",
            payload=body,
        )
        card = payload.get("card")
        if not isinstance(card, Mapping):
            raise WorkerApiError("Worker API returned a malformed card response.")
        return dict(card), self._extract_optional_queue(payload)

    def update_todo_card(
        self,
        repository: str,
        number: int,
        *,
        stage: object = _UNSET,
        claimed_by: object = _UNSET,
        maintainer: object = _UNSET,
        notes: object = _UNSET,
        updated_at: str = "",
    ) -> dict[str, Any]:
        card, _queue = self._update_todo_card_request(
            repository,
            number,
            stage=stage,
            claimed_by=claimed_by,
            maintainer=maintainer,
            notes=notes,
            updated_at=updated_at,
            include_queue=False,
        )
        return card

    def update_todo_card_and_queue(
        self,
        repository: str,
        number: int,
        *,
        stage: object = _UNSET,
        claimed_by: object = _UNSET,
        maintainer: object = _UNSET,
        notes: object = _UNSET,
        updated_at: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        return self._update_todo_card_request(
            repository,
            number,
            stage=stage,
            claimed_by=claimed_by,
            maintainer=maintainer,
            notes=notes,
            updated_at=updated_at,
            include_queue=True,
        )

    def _add_todo_card_request(
        self,
        repository: str,
        number: int,
        *,
        stage: str = "to_test",
        claimed_by: object = _UNSET,
        maintainer: object = _UNSET,
        notes: object = _UNSET,
        updated_at: str = "",
        include_queue: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError("Pull request number is required.")
        body: dict[str, Any] = {
            "repo": repo,
            "number": number,
            "source": "manual",
        }
        if stage:
            body["stage"] = stage
        if claimed_by is not _UNSET:
            body["claimed_by"] = claimed_by
        if maintainer is not _UNSET:
            body["maintainer"] = maintainer
        if notes is not _UNSET:
            body["notes"] = notes
        if updated_at:
            body["updated_at"] = updated_at
        suffix = "?include_queue=1" if include_queue else ""
        payload = self._request_json(
            "POST",
            f"/internal/todo/cards{suffix}",
            payload=body,
        )
        card = payload.get("card")
        if not isinstance(card, Mapping):
            raise WorkerApiError("Worker API returned a malformed card response.")
        return dict(card), self._extract_optional_queue(payload)

    def add_todo_card(
        self,
        repository: str,
        number: int,
        *,
        stage: str = "to_test",
        claimed_by: object = _UNSET,
        maintainer: object = _UNSET,
        notes: object = _UNSET,
        updated_at: str = "",
    ) -> dict[str, Any]:
        card, _queue = self._add_todo_card_request(
            repository,
            number,
            stage=stage,
            claimed_by=claimed_by,
            maintainer=maintainer,
            notes=notes,
            updated_at=updated_at,
            include_queue=False,
        )
        return card

    def add_todo_card_and_queue(
        self,
        repository: str,
        number: int,
        *,
        stage: str = "to_test",
        claimed_by: object = _UNSET,
        maintainer: object = _UNSET,
        notes: object = _UNSET,
        updated_at: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        return self._add_todo_card_request(
            repository,
            number,
            stage=stage,
            claimed_by=claimed_by,
            maintainer=maintainer,
            notes=notes,
            updated_at=updated_at,
            include_queue=True,
        )

    def fetch_insights(self, *, days: int = 30) -> dict[str, Any]:
        if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 90:
            raise ValueError("days must be an integer between 1 and 90")
        payload = self._request_json("GET", f"/internal/insights?days={days}")
        if not isinstance(payload.get("daily"), list) or not isinstance(payload.get("totals"), Mapping):
            raise WorkerApiError("Worker API returned a malformed insights payload.")
        return payload

    def fetch_contributors(
        self,
        repository: str,
        *,
        view: str = "all",
        tier: str = "",
        source: str = "",
        link: str = "",
        role: str = "",
        q: str = "",
        sort: str = "merged_prs",
        order: str = "desc",
        limit: int | None = None,
        offset: int | None = None,
        page: int | None = None,
        page_size: int | None = None,
    ) -> dict[str, Any]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        eff_limit = (
            int(page_size)
            if page_size is not None
            else (int(limit) if limit is not None else (50 if page is not None else 500))
        )
        params = [
            f"repo={quote(repo, safe='')}",
            f"view={quote(view or 'all', safe='')}",
            f"sort={quote(sort or 'merged_prs', safe='')}",
            f"order={quote(order or 'desc', safe='')}",
            f"limit={eff_limit}",
        ]
        if page is not None:
            params.append(f"page={int(page)}")
            params.append(f"page_size={eff_limit}")
        elif offset is not None:
            params.append(f"offset={max(0, int(offset))}")
        elif page_size is not None:
            params.append(f"page_size={int(page_size)}")
        if tier:
            params.append(f"tier={quote(tier, safe='')}")
        if source:
            params.append(f"source={quote(source, safe='')}")
        if link:
            params.append(f"link={quote(link, safe='')}")
        if role:
            params.append(f"role={quote(role, safe='')}")
        if q:
            params.append(f"q={quote(q, safe='')}")
        payload = self._request_json("GET", f"/internal/contributors?{'&'.join(params)}")
        if not isinstance(payload.get("contributors"), list) or not isinstance(payload.get("summary"), Mapping):
            raise WorkerApiError("Worker API returned a malformed contributors payload.")
        return payload

    def fetch_contributor_prs(
        self,
        repository: str,
        contributor_key: str,
        *,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        repo = (repository or "").strip()
        ckey = (contributor_key or "").strip()
        if not _REPO_RE.fullmatch(repo) or not ckey:
            raise ValueError("Invalid repository or contributor key")
        params = [
            f"repo={quote(repo, safe='')}",
            f"key={quote(ckey, safe='')}",
            f"limit={int(limit)}",
            f"offset={max(0, int(offset))}",
        ]
        payload = self._request_json("GET", f"/internal/contributors/prs?{'&'.join(params)}")
        if not isinstance(payload.get("prs"), list):
            raise WorkerApiError("Worker API returned a malformed contributor PRs payload.")
        return payload

    def fetch_monthly_top_contributors(
        self,
        repository: str,
        *,
        month: str = "",
        limit: int = 8,
    ) -> dict[str, Any]:
        repo = (repository or "").strip()
        if not _REPO_RE.fullmatch(repo):
            raise ValueError("Invalid repository")
        params = [
            f"repo={quote(repo, safe='')}",
            f"n={int(limit)}",
        ]
        if (month or "").strip():
            params.append(f"month={quote(month.strip(), safe='')}")
        payload = self._request_json("GET", f"/internal/contributors/monthly-top?{'&'.join(params)}")
        if not isinstance(payload.get("contributors"), list) or not isinstance(payload.get("month"), str):
            raise WorkerApiError("Worker API returned a malformed monthly top contributors payload.")
        return payload

    def fetch_verified_members(
        self,
        *,
        q: str = "",
        limit: int = 500,
        offset: int = 0,
    ) -> dict[str, Any]:
        params = [
            f"limit={max(1, min(int(limit), 10000))}",
            f"offset={max(0, int(offset))}",
        ]
        cleaned_q = (q or "").strip()
        if cleaned_q:
            params.append(f"q={quote(cleaned_q[:120], safe='')}")
        payload = self._request_json("GET", f"/internal/verified-members?{'&'.join(params)}")
        if not isinstance(payload.get("members"), list) or not isinstance(payload.get("summary"), Mapping):
            raise WorkerApiError("Worker API returned a malformed verified members payload.")
        return payload

    def upsert_verified_member(
        self,
        member: Mapping[str, Any],
        *,
        assign_role: bool = False,
        role_id: str | None = None,
        unverified_role_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "discord_user_id": str(member.get("discord_user_id") or "").strip(),
            "discord_username": str(member.get("discord_username") or ""),
            "discord_global_name": str(member.get("discord_global_name") or ""),
            "email": str(member.get("email") or ""),
            "email_verified": bool(member.get("email_verified")),
            "guild_id": str(member.get("guild_id") or ""),
        }
        if member.get("role_assigned_at"):
            body["role_assigned_at"] = str(member["role_assigned_at"])
        if member.get("verified_at"):
            body["verified_at"] = str(member["verified_at"])
        if member.get("updated_at"):
            body["updated_at"] = str(member["updated_at"])
        clean_sid = str(session_id or "").strip().lower()
        if clean_sid:
            body["session_id"] = clean_sid
        if assign_role:
            body["assign_role"] = True
            if role_id:
                body["role_id"] = str(role_id).strip()
            if unverified_role_id:
                body["unverified_role_id"] = str(unverified_role_id).strip()
        payload = self._request_json("PUT", "/internal/verified-members", payload=body)
        if not isinstance(payload.get("member"), Mapping):
            raise WorkerApiError("Worker API returned a malformed verified member response.")
        return payload

    def record_verification_event(
        self,
        event_type: str,
        *,
        guild_id: str = "",
        detail: str = "",
        created_at: str = "",
        session_id: str = "",
        discord_user_id: str = "",
        timeout_seconds: float = 1.5,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "event_type": str(event_type or "").strip().lower(),
        }
        if guild_id:
            body["guild_id"] = str(guild_id).strip()
        if detail:
            body["detail"] = str(detail).strip()[:64]
        if created_at:
            body["created_at"] = str(created_at).strip()
        if session_id:
            body["session_id"] = str(session_id).strip().lower()
        if discord_user_id:
            body["discord_user_id"] = str(discord_user_id).strip()
        payload = self._request_json(
            "POST",
            "/internal/verification-events",
            payload=body,
            timeout_seconds=timeout_seconds,
        )
        if not isinstance(payload.get("event"), Mapping):
            raise WorkerApiError("Worker API returned a malformed verification event response.")
        return payload

    def fetch_verification_metrics(
        self,
        *,
        days: int | str | None = 30,
        guild_id: str = "",
    ) -> dict[str, Any]:
        params: list[str] = []
        if days is None or (isinstance(days, str) and days.strip().lower() == "all"):
            params.append("days=all")
        else:
            if isinstance(days, bool):
                raise ValueError("days must be 'all' or an integer between 1 and 365")
            days_int = int(days)
            if not 1 <= days_int <= 365:
                raise ValueError("days must be 'all' or an integer between 1 and 365")
            params.append(f"days={days_int}")
        clean_gid = (guild_id or "").strip()
        if clean_gid:
            params.append(f"guild_id={quote(clean_gid, safe='')}")
        payload = self._request_json("GET", f"/internal/verification-metrics?{'&'.join(params)}")
        if (
            not isinstance(payload.get("summary"), Mapping)
            or not isinstance(payload.get("derived"), Mapping)
            or not isinstance(payload.get("by_day"), list)
        ):
            raise WorkerApiError("Worker API returned a malformed verification metrics payload.")
        return payload
