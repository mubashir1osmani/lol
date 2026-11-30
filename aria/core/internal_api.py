"""Internal HTTP API served by the worker for the Aria dashboard.

Binds to ``0.0.0.0`` on ``INTERNAL_API_PORT`` (default ``10000``) only when
``INTERNAL_API_TOKEN`` is configured. Runs on the worker's shared persistent
asyncio loop, using ``aiohttp.web`` when installed (reusing discord.py/litellm
dependencies) and falling back to a stdlib ``asyncio`` HTTP/1.1 server so
offline tests run with zero third-party packages.

Every request requires ``Authorization: Bearer <INTERNAL_API_TOKEN>``.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

from aria.core.async_loop import get_shared_loop
from aria.core.config import Config, is_discord_id
from aria.core.insights import (
    DEFAULT_INSIGHTS_GUILD_ID,
    build_insights_snapshot,
    parse_insights_days,
    target_guild_id,
)
from aria.core.store import Store, normalize_claim_name
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

DEFAULT_INTERNAL_API_HOST = "0.0.0.0"
DEFAULT_INTERNAL_API_PORT = 10000
MAX_BODY_BYTES = 8_192
MAX_HEADER_BYTES = 16_384
MAX_REQUEST_LINE_BYTES = 2_048
MAX_HEADER_COUNT = 64
READ_TIMEOUT_SECONDS = 10.0

MAX_QUEUE_ITEMS = 500
MAX_CLAIM_ITEMS = 500
MAX_LOGIN_MAP_ENTRIES = 2_000
MAX_PR_NUMBER = 10_000_000

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+$")
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}


def verify_bearer_token(authorization: str | None, expected_token: str) -> bool:
    """Return True only for an exact ``Authorization: Bearer <token>`` match."""
    if not expected_token or any(ch.isspace() for ch in expected_token):
        return False
    if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
        return False
    provided = authorization[7:]
    if not provided or any(ch.isspace() for ch in provided):
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8"))


def _clean_text(raw: object, *, limit: int) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _valid_login(raw: object) -> str:
    text = str(raw or "").strip()
    if not text or text.endswith("[bot]") or not _LOGIN_RE.fullmatch(text):
        return ""
    return text


def _validate_repository(raw: object, *, default: str) -> str:
    repo = str(raw if raw is not None else default).strip()
    if not repo:
        repo = default
    if len(repo) > 120 or not _REPO_RE.fullmatch(repo):
        raise ValueError("Invalid repository")
    return repo


def _parse_pr_number(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("Pull request number must be a positive integer")
    if raw <= 0 or raw > MAX_PR_NUMBER:
        raise ValueError("Pull request number out of range")
    return raw


def _parse_pr_number_segment(segment: str) -> int:
    if not _POSITIVE_INT_RE.fullmatch(segment):
        raise ValueError("Pull request number must be a positive integer")
    number = int(segment)
    if number > MAX_PR_NUMBER:
        raise ValueError("Pull request number out of range")
    return number


def _parse_limit(raw: str | None, *, default: int, maximum: int) -> int:
    if raw is None or not raw.strip():
        return default
    text = raw.strip()
    if not _POSITIVE_INT_RE.fullmatch(text):
        raise ValueError(f"limit must be an integer between 1 and {maximum}")
    value = int(text)
    if value > maximum:
        raise ValueError(f"limit must be an integer between 1 and {maximum}")
    return value


def _parse_claimed_at(raw: object, *, now_fn: Callable[[], datetime]) -> str:
    if raw is None or str(raw).strip() == "":
        moment = now_fn()
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat()
    if not isinstance(raw, str):
        raise ValueError("claimed_at must be an ISO-8601 timestamp")
    text = raw.strip()
    if len(text) > 40:
        raise ValueError("claimed_at must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as err:
        raise ValueError("claimed_at must be an ISO-8601 timestamp") from err
    if parsed.tzinfo is None:
        raise ValueError("claimed_at must include a timezone")
    return text


def _single_query_param(query: Mapping[str, list[str]], name: str) -> str | None:
    values = query.get(name)
    if not values:
        return None
    if len(values) > 1:
        raise ValueError(f"Duplicate query parameter: {name}")
    return values[0]


def _better_match(current: Mapping[str, Any] | None, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    if current is None:
        return candidate
    current_conf = float(current.get("confidence") or 0)
    candidate_conf = float(candidate.get("confidence") or 0)
    if candidate_conf > current_conf:
        return candidate
    if candidate_conf < current_conf:
        return current
    if str(candidate.get("matched_at") or "") > str(current.get("matched_at") or ""):
        return candidate
    return current


def _earliest_poster(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(rows, key=lambda row: (str(row.get("ts") or ""), str(row.get("message_id") or "")))


def _latest_ts(rows: list[dict[str, Any]]) -> str:
    return max(str(row.get("ts") or "") for row in rows)


def build_pr_queue_snapshot(
    store: Store,
    repository: str,
    *,
    limit: int | None = MAX_QUEUE_ITEMS,
) -> dict[str, Any]:
    """Read the PR queue data needed by the dashboard Todo tab from ``store``."""
    repo = _validate_repository(repository, default=repository)
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in store.all_pr_link_posters(repo):
        number = int(row["pr_number"])
        grouped.setdefault(number, []).append(row)

    claims = {int(row["number"]): row for row in store.pr_claims(repo)}
    all_links = store.all_links()
    link_by_discord = {str(row["discord_id"]): row for row in all_links}
    link_by_login = {str(row["github_login"]).lower(): row for row in all_links}

    match_by_discord: dict[str, Mapping[str, Any]] = {}
    match_by_login: dict[str, Mapping[str, Any]] = {}
    for row in store.all_confirmed_matches():
        discord_id = str(row.get("discord_id") or "")
        if is_discord_id(discord_id):
            match_by_discord[discord_id] = _better_match(match_by_discord.get(discord_id), row)
        login = str(row.get("github_login") or "").lower()
        if login:
            match_by_login[login] = row

    ordered_entries: list[tuple[str, int, dict[str, Any], str]] = []
    for number, rows in grouped.items():
        poster = _earliest_poster(rows)
        shared_at = str(poster.get("ts") or "")
        ordered_entries.append((shared_at, number, poster, _latest_ts(rows)))
    ordered_entries.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)

    truncated = False
    if limit is not None and len(ordered_entries) > limit:
        ordered_entries = ordered_entries[:limit]
        truncated = True

    items: list[dict[str, Any]] = []
    for shared_at, number, poster, latest_shared_at in ordered_entries:
        poster_id = str(poster.get("discord_id") or "")
        if not is_discord_id(poster_id):
            poster_id = ""
        merged = store.get_pull(repo, number)
        merged_login = _valid_login(merged.get("github_login")) if merged else ""
        merged_title = _clean_text(merged.get("title"), limit=180) if merged else ""

        linked_login = ""
        if poster_id:
            linked = link_by_discord.get(poster_id)
            if linked:
                linked_login = _valid_login(linked.get("github_login"))
            if not linked_login:
                matched = match_by_discord.get(poster_id)
                if matched:
                    linked_login = _valid_login(matched.get("github_login"))

        claim = claims.get(number)
        claimed_by = _clean_text(claim.get("claimed_by"), limit=40) if claim else ""
        claimed_at = str(claim.get("claimed_at") or "") if claim and claimed_by else ""

        items.append({
            "pr_number": number,
            "poster_discord_id": poster_id,
            "shared_at": shared_at,
            "latest_shared_at": latest_shared_at,
            "merged": merged is not None,
            "merged_title": merged_title,
            "merged_login": merged_login,
            "linked_login": linked_login,
            "claimed_by": claimed_by,
            "claimed_at": claimed_at,
        })

    login_discord_map: dict[str, str] = {}
    for login_key, row in link_by_login.items():
        if len(login_discord_map) >= MAX_LOGIN_MAP_ENTRIES:
            break
        did = str(row.get("discord_id") or "")
        if login_key and is_discord_id(did):
            login_discord_map[login_key] = did
    for login_key, row in match_by_login.items():
        if len(login_discord_map) >= MAX_LOGIN_MAP_ENTRIES:
            break
        if login_key in login_discord_map:
            continue
        did = str(row.get("discord_id") or "")
        if login_key and is_discord_id(did):
            login_discord_map[login_key] = did

    return {
        "repository": repo,
        "source": "pr_link_posters",
        "truncated": truncated,
        "items": items,
        "login_discord_map": login_discord_map,
    }


def _read_claims_payload(store: Store, repository: str, *, limit: int) -> dict[str, Any]:
    rows = store.pr_claims(repository)
    truncated = len(rows) > limit
    claims: list[dict[str, Any]] = []
    for row in rows[:limit]:
        claimed_by = _clean_text(row.get("claimed_by"), limit=40)
        if not claimed_by:
            continue
        claims.append({
            "repository": str(row.get("repository") or repository.lower()),
            "number": int(row["number"]),
            "claimed_by": claimed_by,
            "claimed_at": str(row.get("claimed_at") or ""),
        })
    return {
        "repository": repository,
        "truncated": truncated,
        "claims": claims,
    }


def _parse_json_object(body: bytes) -> dict[str, Any]:
    if not body:
        raise ValueError("Expected JSON body")
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError("Invalid JSON body") from err
    if not isinstance(decoded, dict):
        raise ValueError("Expected JSON object")
    return decoded


def dispatch_internal_request(
    store: Store,
    default_repository: str,
    expected_token: str,
    *,
    method: str,
    target: str,
    authorization: str | None,
    body: bytes = b"",
    now: Callable[[], datetime] | None = None,
    default_guild_id: str | None = None,
    default_members_intent: bool = False,
    channel_resolver: Callable[[str, str], str | None] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Authenticate, validate, and execute one internal API request."""
    if not verify_bearer_token(authorization, expected_token):
        return 401, {"error": "unauthorized"}

    if len(body) > MAX_BODY_BYTES:
        return 413, {"error": "payload too large"}

    verb = (method or "").upper()
    parts = urlsplit(target or "/")
    path = parts.path or "/"
    query = parse_qs(parts.query, keep_blank_values=True)
    now_fn = now or (lambda: datetime.now(timezone.utc))

    try:
        if path == "/internal/insights":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            days = parse_insights_days(_single_query_param(query, "days"))
            raw_gid = _single_query_param(query, "guild_id")
            if raw_gid is not None and raw_gid.strip():
                gid = raw_gid.strip()
                if not is_discord_id(gid):
                    raise ValueError("guild_id must be a Discord guild ID")
            else:
                gid = default_guild_id or DEFAULT_INSIGHTS_GUILD_ID
            return 200, build_insights_snapshot(
                store,
                guild_id=gid,
                days=days,
                now=now_fn(),
                default_members_intent=default_members_intent,
                channel_resolver=channel_resolver,
            )

        if path == "/internal/pr-queue":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            limit = _parse_limit(
                _single_query_param(query, "limit"),
                default=MAX_QUEUE_ITEMS,
                maximum=MAX_QUEUE_ITEMS,
            )
            return 200, build_pr_queue_snapshot(store, repo, limit=limit)

        if path == "/internal/claims":
            if verb == "GET":
                repo = _validate_repository(
                    _single_query_param(query, "repo"),
                    default=default_repository,
                )
                limit = _parse_limit(
                    _single_query_param(query, "limit"),
                    default=MAX_CLAIM_ITEMS,
                    maximum=MAX_CLAIM_ITEMS,
                )
                return 200, _read_claims_payload(store, repo, limit=limit)
            if verb == "POST":
                payload = _parse_json_object(body)
                number = _parse_pr_number(payload.get("number"))
                repo = _validate_repository(payload.get("repo"), default=default_repository)
                claimed_by = normalize_claim_name(payload.get("claimed_by"))
                claimed_at = _parse_claimed_at(payload.get("claimed_at"), now_fn=now_fn)
                store.claim_pr(repo, number, claimed_by, claimed_at)
                return 200, {
                    "claim": {
                        "repository": repo.lower(),
                        "number": number,
                        "claimed_by": claimed_by,
                        "claimed_at": claimed_at,
                    }
                }
            return 405, {"error": "method not allowed"}

        if path.startswith("/internal/claims/"):
            segment = path[len("/internal/claims/") :]
            if not segment or "/" in segment:
                return 404, {"error": "not found"}
            if verb not in {"PUT", "DELETE"}:
                return 405, {"error": "method not allowed"}
            number = _parse_pr_number_segment(segment)
            if verb == "PUT":
                payload = _parse_json_object(body)
                if "number" in payload and payload.get("number") is not None:
                    body_number = _parse_pr_number(payload.get("number"))
                    if body_number != number:
                        raise ValueError("Pull request number in body does not match URL")
                repo = _validate_repository(
                    payload.get("repo") or _single_query_param(query, "repo"),
                    default=default_repository,
                )
                claimed_by = normalize_claim_name(payload.get("claimed_by"))
                claimed_at = _parse_claimed_at(payload.get("claimed_at"), now_fn=now_fn)
                store.claim_pr(repo, number, claimed_by, claimed_at)
                return 200, {
                    "claim": {
                        "repository": repo.lower(),
                        "number": number,
                        "claimed_by": claimed_by,
                        "claimed_at": claimed_at,
                    }
                }
            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            released = store.release_pr_claim(repo, number)
            return 200, {
                "repository": repo.lower(),
                "number": number,
                "released": bool(released),
            }
    except ValueError as err:
        return 400, {"error": str(err)}

    return 404, {"error": "not found"}


def _encode_json_body(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _status_phrase(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def _format_http_response(status: int, payload: Mapping[str, Any]) -> bytes:
    body = _encode_json_body(payload)
    lines = [
        f"HTTP/1.1 {status} {_status_phrase(status)}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        "Cache-Control: no-store",
        "X-Content-Type-Options: nosniff",
        "Connection: close",
        "",
        "",
    ]
    return "\r\n".join(lines).encode("ascii") + body


async def _handle_asyncio_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    store: Store,
    default_repository: str,
    expected_token: str,
    default_guild_id: str | None = None,
    default_members_intent: bool = False,
    channel_resolver_getter: Callable[[], Callable[[str, str], str | None] | None] | None = None,
) -> None:
    try:
        try:
            raw_line = await asyncio.wait_for(
                reader.readuntil(b"\r\n"),
                timeout=READ_TIMEOUT_SECONDS,
            )
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            return
        except asyncio.LimitOverrunError:
            writer.write(_format_http_response(414, {"error": "request line too long"}))
            await writer.drain()
            return

        if len(raw_line) > MAX_REQUEST_LINE_BYTES:
            writer.write(_format_http_response(414, {"error": "request line too long"}))
            await writer.drain()
            return

        try:
            request_line = raw_line.decode("latin-1").rstrip("\r\n")
            method, target, version = request_line.split(" ", 2)
        except ValueError:
            writer.write(_format_http_response(400, {"error": "malformed request line"}))
            await writer.drain()
            return
        if not version.startswith("HTTP/1."):
            writer.write(_format_http_response(400, {"error": "unsupported HTTP version"}))
            await writer.drain()
            return

        headers: dict[str, str] = {}
        header_bytes = 0
        header_count = 0
        while True:
            try:
                line = await asyncio.wait_for(
                    reader.readuntil(b"\r\n"),
                    timeout=READ_TIMEOUT_SECONDS,
                )
            except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                return
            except asyncio.LimitOverrunError:
                writer.write(_format_http_response(431, {"error": "headers too large"}))
                await writer.drain()
                return
            header_bytes += len(line)
            if header_bytes > MAX_HEADER_BYTES:
                writer.write(_format_http_response(431, {"error": "headers too large"}))
                await writer.drain()
                return
            if line == b"\r\n":
                break
            header_count += 1
            if header_count > MAX_HEADER_COUNT:
                writer.write(_format_http_response(431, {"error": "too many headers"}))
                await writer.drain()
                return
            decoded = line.decode("latin-1").rstrip("\r\n")
            if ":" not in decoded:
                writer.write(_format_http_response(400, {"error": "malformed header"}))
                await writer.drain()
                return
            name, value = decoded.split(":", 1)
            headers[name.strip().lower()] = value.strip()

        auth_header = headers.get("authorization")
        if not verify_bearer_token(auth_header, expected_token):
            writer.write(_format_http_response(401, {"error": "unauthorized"}))
            await writer.drain()
            return

        if "transfer-encoding" in headers:
            writer.write(_format_http_response(411, {"error": "chunked encoding unsupported"}))
            await writer.drain()
            return

        body = b""
        raw_cl = headers.get("content-length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl)
            except ValueError:
                writer.write(_format_http_response(400, {"error": "invalid Content-Length"}))
                await writer.drain()
                return
            if content_length < 0:
                writer.write(_format_http_response(400, {"error": "invalid Content-Length"}))
                await writer.drain()
                return
            if content_length > MAX_BODY_BYTES:
                writer.write(_format_http_response(413, {"error": "payload too large"}))
                await writer.drain()
                return
            if content_length > 0:
                try:
                    body = await asyncio.wait_for(
                        reader.readexactly(content_length),
                        timeout=READ_TIMEOUT_SECONDS,
                    )
                except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                    return

        try:
            resolver = channel_resolver_getter() if channel_resolver_getter is not None else None
            status, payload = await asyncio.to_thread(
                dispatch_internal_request,
                store,
                default_repository,
                expected_token,
                method=method,
                target=target,
                authorization=auth_header,
                body=body,
                default_guild_id=default_guild_id,
                default_members_intent=default_members_intent,
                channel_resolver=resolver,
            )
        except Exception:
            log.exception("Internal API request failed")
            status, payload = 500, {"error": "internal error"}

        writer.write(_format_http_response(status, payload))
        await writer.drain()
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


def _build_aiohttp_app(
    store: Store,
    default_repository: str,
    expected_token: str,
    *,
    default_guild_id: str | None = None,
    default_members_intent: bool = False,
    channel_resolver_getter: Callable[[], Callable[[str, str], str | None] | None] | None = None,
) -> Any:
    from aiohttp import web

    async def handle_any(request: Any) -> Any:
        auth_header = request.headers.get("Authorization")
        if not verify_bearer_token(auth_header, expected_token):
            return web.Response(
                status=401,
                body=_encode_json_body({"error": "unauthorized"}),
                content_type="application/json",
                headers=_SECURITY_HEADERS,
            )
        raw_cl = request.headers.get("Content-Length")
        if raw_cl is not None:
            try:
                cl_value = int(raw_cl)
            except ValueError:
                return web.Response(
                    status=400,
                    body=_encode_json_body({"error": "invalid Content-Length"}),
                    content_type="application/json",
                    headers=_SECURITY_HEADERS,
                )
            if cl_value < 0:
                return web.Response(
                    status=400,
                    body=_encode_json_body({"error": "invalid Content-Length"}),
                    content_type="application/json",
                    headers=_SECURITY_HEADERS,
                )
            if cl_value > MAX_BODY_BYTES:
                return web.Response(
                    status=413,
                    body=_encode_json_body({"error": "payload too large"}),
                    content_type="application/json",
                    headers=_SECURITY_HEADERS,
                )
        try:
            body = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return web.Response(
                status=413,
                body=_encode_json_body({"error": "payload too large"}),
                content_type="application/json",
                headers=_SECURITY_HEADERS,
            )
        try:
            resolver = channel_resolver_getter() if channel_resolver_getter is not None else None
            status, payload = await asyncio.to_thread(
                dispatch_internal_request,
                store,
                default_repository,
                expected_token,
                method=request.method,
                target=request.raw_path,
                authorization=auth_header,
                body=body,
                default_guild_id=default_guild_id,
                default_members_intent=default_members_intent,
                channel_resolver=resolver,
            )
        except Exception:
            log.exception("Internal API request failed")
            status, payload = 500, {"error": "internal error"}
        return web.Response(
            status=status,
            body=_encode_json_body(payload),
            content_type="application/json",
            headers=_SECURITY_HEADERS,
        )

    app = web.Application(client_max_size=MAX_BODY_BYTES)
    app.router.add_route("*", "/{tail:.*}", handle_any)
    return app


@dataclass
class InternalAPIServer:
    """Running internal HTTP API server bound to the worker's asyncio loop."""

    host: str
    port: int
    backend: str
    loop: asyncio.AbstractEventLoop
    store: Store
    _owns_store: bool
    _stop_coro: Callable[[], Any]
    _channel_resolver_holder: list[Callable[[str, str], str | None] | None] | None = None
    _stopped: bool = False

    def set_channel_resolver(self, resolver: Callable[[str, str], str | None] | None) -> None:
        if self._channel_resolver_holder is not None:
            self._channel_resolver_holder[0] = resolver

    def stop(self, *, timeout: float = 5.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            if self.loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self._stop_coro(), self.loop)
                future.result(timeout=timeout)
        except Exception:
            log.warning("Internal API server shutdown timed out or failed", exc_info=True)
        finally:
            if self._owns_store:
                self.store.close()


def _aiohttp_available() -> bool:
    try:
        import aiohttp.web  # noqa: F401

        return True
    except ImportError:
        return False


def start_internal_api_server(
    config: Config,
    store: Store | None = None,
    *,
    host: str = DEFAULT_INTERNAL_API_HOST,
    port: int | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    prefer_aiohttp: bool = True,
    channel_resolver: Callable[[str, str], str | None] | None = None,
) -> InternalAPIServer:
    """Start the internal HTTP API on the worker's asyncio loop."""
    token = (config.internal_api_token or "").strip()
    if not token:
        raise ValueError("INTERNAL_API_TOKEN must be set to start the internal API")

    bind_port = config.internal_api_port if port is None else int(port)
    target_loop = loop or get_shared_loop()
    owns_store = store is None
    active_store = store if store is not None else Store(config.roles_db_path)
    default_guild_id = target_guild_id(config)
    default_members_intent = bool(config.discord_members_intent)
    resolver_holder: list[Callable[[str, str], str | None] | None] = [channel_resolver]

    use_aiohttp = bool(prefer_aiohttp and _aiohttp_available())

    async def _start_aiohttp() -> tuple[int, Callable[[], Any]]:
        from aiohttp import web

        app = _build_aiohttp_app(
            active_store,
            config.github_repository,
            token,
            default_guild_id=default_guild_id,
            default_members_intent=default_members_intent,
            channel_resolver_getter=lambda: resolver_holder[0],
        )
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, host=host, port=bind_port, reuse_address=True)
            await site.start()
        except Exception:
            await runner.cleanup()
            raise
        actual_port = bind_port
        inner = getattr(site, "_server", None)
        sockets = getattr(inner, "sockets", None) or ()
        if sockets:
            actual_port = int(sockets[0].getsockname()[1])

        async def _cleanup() -> None:
            await runner.cleanup()

        return actual_port, _cleanup

    async def _start_asyncio() -> tuple[int, Callable[[], Any]]:
        async def _on_connect(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            await _handle_asyncio_connection(
                reader,
                writer,
                store=active_store,
                default_repository=config.github_repository,
                expected_token=token,
                default_guild_id=default_guild_id,
                default_members_intent=default_members_intent,
                channel_resolver_getter=lambda: resolver_holder[0],
            )

        server = await asyncio.start_server(
            _on_connect,
            host=host,
            port=bind_port,
            reuse_address=True,
            limit=MAX_HEADER_BYTES,
        )
        actual_port = bind_port
        if server.sockets:
            actual_port = int(server.sockets[0].getsockname()[1])

        async def _cleanup() -> None:
            server.close()
            await server.wait_closed()

        return actual_port, _cleanup

    try:
        starter = _start_aiohttp() if use_aiohttp else _start_asyncio()
        future = asyncio.run_coroutine_threadsafe(starter, target_loop)
        actual_port, stop_coro = future.result(timeout=10.0)
    except Exception:
        if owns_store:
            active_store.close()
        raise

    backend = "aiohttp" if use_aiohttp else "asyncio"
    log.info(
        "Internal API server listening on %s:%s (backend=%s)",
        host,
        actual_port,
        backend,
    )
    return InternalAPIServer(
        host=host,
        port=actual_port,
        backend=backend,
        loop=target_loop,
        store=active_store,
        _owns_store=owns_store,
        _stop_coro=stop_coro,
        _channel_resolver_holder=resolver_holder,
    )


def start_internal_api_if_configured(
    config: Config,
    store: Store | None = None,
) -> InternalAPIServer | None:
    """Start the internal API server only when ``INTERNAL_API_TOKEN`` is set."""
    if not config.internal_api_token:
        return None
    try:
        return start_internal_api_server(config, store=store)
    except OSError as err:
        log.error("Internal API server failed to start on 0.0.0.0:%s: %s", config.internal_api_port, err)
        return None


def stop_internal_api_server(server: InternalAPIServer) -> None:
    """Stop a running internal API server cleanly."""
    server.stop()
