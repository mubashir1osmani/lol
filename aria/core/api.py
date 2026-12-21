import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from aria.core.config import is_discord_id
from aria.core.schedule import iso, parse_time
from aria.integrations.releases import RELEASE_INDEX, parse_release_index, parse_new_contributors, release_url


GITHUB_API = "https://api.github.com"
DISCORD_API = "https://discord.com/api/v10"
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_last_search_request = 0.0


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        # Never forward bot/API credentials to a redirect destination.
        raise RuntimeError("API redirects are disabled")


# Do not let HTTP(S)_PROXY environment variables reroute credentialed requests.
_open_request = build_opener(ProxyHandler({}), _NoRedirects()).open


_OWNER_REPO = r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
_SNOWFLAKE = r"[1-9][0-9]{0,19}"
_PR_NUMBER = r"[1-9][0-9]*"
_RELEASE_TAG_REF = r"v?[0-9]+\.[0-9]+\.[0-9]+(?:[._-][A-Za-z0-9]+)*"
_COMPARE_REF = rf"(?:[0-9a-fA-F]{{40}}|{_RELEASE_TAG_REF})"
_COMPARE_REF_RE = re.compile(rf"^{_COMPARE_REF}$")
# Interaction tokens are untrusted path segments. Keep them to one segment.
_INTERACTION_TOKEN = r"[A-Za-z0-9._~=-]{10,256}"


_ALLOWED_PROJECT_V2_MUTATIONS = frozenset({
    "addProjectV2ItemById",
    "updateProjectV2ItemFieldValue",
})


def _allowed_project_v2_mutation(folded: str) -> bool:
    """Allow only single-operation GitHub Projects v2 board add/update mutations."""
    if not re.match(r"^mutation\b", folded, re.I):
        return False
    # Reject multiple operations, subscriptions, or comments/strings hiding other fields.
    if re.search(r"\b(subscription|fragment)\b", folded, re.I):
        return False
    if len(re.findall(r"\bmutation\b", folded, re.I)) != 1:
        return False
    open_brace = folded.find("{")
    if open_brace < 0 or not folded.endswith("}"):
        return False
    # Walk the top-level selection set (brace depth 1, paren depth 0) and inspect every field name.
    brace_depth = 0
    paren_depth = 0
    in_string = False
    escaped = False
    top_tokens: list[str] = []
    token_chars: list[str] = []
    for ch in folded[open_brace:]:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if brace_depth == 1 and paren_depth == 0 and token_chars:
                top_tokens.append("".join(token_chars))
                token_chars = []
            brace_depth += 1
            continue
        if ch == "}":
            if brace_depth == 1 and paren_depth == 0 and token_chars:
                top_tokens.append("".join(token_chars))
                token_chars = []
            brace_depth -= 1
            if brace_depth < 0:
                return False
            continue
        if brace_depth == 1:
            if ch == "(":
                if paren_depth == 0 and token_chars:
                    top_tokens.append("".join(token_chars))
                    token_chars = []
                paren_depth += 1
                continue
            if ch == ")":
                paren_depth -= 1
                if paren_depth < 0:
                    return False
                continue
            if paren_depth == 0:
                if ch.isalnum() or ch in "_:":
                    token_chars.append(ch)
                elif token_chars:
                    top_tokens.append("".join(token_chars))
                    token_chars = []
    if brace_depth != 0 or paren_depth != 0 or in_string:
        return False
    # Resolve optional GraphQL aliases (e.g. "item: addProjectV2ItemById" -> "addProjectV2ItemById").
    fields: list[str] = []
    skip_alias = False
    for tok in top_tokens:
        if tok == ":":
            skip_alias = True
            continue
        if tok.endswith(":"):
            skip_alias = True
            continue
        if ":" in tok:
            fields.append(tok.split(":", 1)[1])
            skip_alias = False
            continue
        if skip_alias:
            fields.append(tok)
            skip_alias = False
            continue
        fields.append(tok)
    return bool(fields) and all(field in _ALLOWED_PROJECT_V2_MUTATIONS for field in fields)


def _graphql_query_allowed(request: Request) -> bool:
    """Allow read-only GraphQL queries plus the two Projects v2 board mutations."""
    if request.get_method() != "POST" or urlsplit(request.full_url).query:
        return False
    data = request.data
    if not isinstance(data, bytes) or not data or len(data) > 20_000:
        return False
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or set(payload) - {"query", "variables"}:
        return False
    query = payload.get("query")
    variables = payload.get("variables", {})
    if not isinstance(query, str) or not query.strip() or len(query) > 10_000:
        return False
    if variables is not None and not isinstance(variables, dict):
        return False
    folded = " ".join(query.split())
    if re.search(r"\bsubscription\b", folded, re.I):
        return False
    if re.search(r"\bmutation\b", folded, re.I):
        return _allowed_project_v2_mutation(folded)
    return re.match(r"^(?:query(?:\s|\(|\{)|\{)", folded, re.I) is not None


def _github_request_allowed(method: str, path: str) -> bool:
    pull = rf"/repos/{_OWNER_REPO}/pulls/{_PR_NUMBER}"
    issue = rf"/repos/{_OWNER_REPO}/issues/{_PR_NUMBER}"
    commit = rf"/repos/{_OWNER_REPO}/commits/[0-9a-fA-F]{{40}}"
    short_commit = rf"/repos/{_OWNER_REPO}/commits/[0-9a-fA-F]{{7,40}}"
    compare = rf"/repos/{_OWNER_REPO}/compare/{_COMPARE_REF}\.\.\.{_COMPARE_REF}"
    check_run = rf"/repos/{_OWNER_REPO}/check-runs/{_PR_NUMBER}"
    if method == "GET" and (
        re.fullmatch(pull, path)
        or re.fullmatch(pull + r"/files", path)
        or re.fullmatch(pull + r"/commits", path)
        or re.fullmatch(pull + r"/reviews", path)
        or re.fullmatch(pull + r"/comments", path)
        or re.fullmatch(issue, path)
        or re.fullmatch(issue + r"/comments", path)
        or re.fullmatch(issue + r"/timeline", path)  # outcome learning: reverts and fixes cross-reference the PR
        or re.fullmatch(short_commit, path)
        or re.fullmatch(commit + r"/check-runs", path)
        or re.fullmatch(commit + r"/status", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}/actions/runs", path)
        or re.fullmatch(compare, path)
        or re.fullmatch(check_run, path)
        or re.fullmatch(check_run + r"/annotations", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}/contents(?:/[^/]+)+", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}/pulls", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}/issues", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}/releases", path)
        or re.fullmatch(rf"/repos/{_OWNER_REPO}/collaborators/[A-Za-z0-9-]+/permission", path)
        or re.fullmatch(r"/orgs/[A-Za-z0-9._-]+/public_members", path)
        or re.fullmatch(r"/users/[A-Za-z0-9-]+", path)
        or re.fullmatch(r"/users/[A-Za-z0-9-]+/repos", path)
        or re.fullmatch(r"/gists/[0-9a-fA-F]{8,64}", path)
        or path in {"/search/issues", "/search/code", "/search/users", "/user"}
    ):
        return True
    # The only GitHub write: an optional invite comment on a merged pull request.
    # PR pre-review must not approve, merge, or comment. GraphQL is query-only.
    return method == "POST" and re.fullmatch(
        rf"/repos/{_OWNER_REPO}/issues/{_PR_NUMBER}/comments", path
    ) is not None


def _discord_request_allowed(method: str, path: str) -> bool:
    if method == "GET" and (
        re.fullmatch(rf"/api/v10/channels/{_SNOWFLAKE}(?:/messages)?", path)
        or re.fullmatch(rf"/api/v10/channels/{_SNOWFLAKE}/messages/{_SNOWFLAKE}", path)
    ):
        return True
    if method == "POST" and re.fullmatch(rf"/api/v10/channels/{_SNOWFLAKE}/messages", path):
        return True
    # A public thread hung off an existing message. One thread per message.
    if method == "POST" and re.fullmatch(
        rf"/api/v10/channels/{_SNOWFLAKE}/messages/{_SNOWFLAKE}/threads", path
    ):
        return True
    # Edit a message this bot already posted. Not roles, members, or channels.
    if method == "PATCH" and re.fullmatch(
        rf"/api/v10/channels/{_SNOWFLAKE}/messages/{_SNOWFLAKE}", path
    ):
        return True
    if method == "GET" and (
        re.fullmatch(rf"/api/v10/guilds/{_SNOWFLAKE}/channels", path)
        or re.fullmatch(rf"/api/v10/guilds/{_SNOWFLAKE}/members", path)
        or re.fullmatch(rf"/api/v10/guilds/{_SNOWFLAKE}/members/{_SNOWFLAKE}", path)
        or re.fullmatch(rf"/api/v10/guilds/{_SNOWFLAKE}/members/search", path)
        or re.fullmatch(rf"/api/v10/guilds/{_SNOWFLAKE}/messages/search", path)
        or re.fullmatch(rf"/api/v10/users/{_SNOWFLAKE}", path)
    ):
        return True
    # Add or remove an existing contributor role on a member. Creating/deleting
    # roles, kicking/banning/editing members, and deleting channels stay blocked.
    if method in {"PUT", "DELETE"} and re.fullmatch(
        rf"/api/v10/guilds/{_SNOWFLAKE}/members/{_SNOWFLAKE}/roles/{_SNOWFLAKE}", path
    ):
        return True
    if method == "PUT" and re.fullmatch(
        rf"/api/v10/applications/{_SNOWFLAKE}/guilds/{_SNOWFLAKE}/commands", path
    ):
        return True
    # React to a message the bot is about to review. Not a reaction delete.
    if method == "PUT" and re.fullmatch(
        rf"/api/v10/channels/{_SNOWFLAKE}/messages/{_SNOWFLAKE}/reactions/[^/]+/@me", path
    ):
        return True
    # Deferred slash-command replies: edit @original or post follow-up chunks.
    if method == "PATCH" and re.fullmatch(
        rf"/api/v10/webhooks/{_SNOWFLAKE}/{_INTERACTION_TOKEN}/messages/@original", path
    ):
        return True
    return method == "POST" and re.fullmatch(
        rf"/api/v10/webhooks/{_SNOWFLAKE}/{_INTERACTION_TOKEN}", path
    ) is not None


_DOCS_KB_PATHS = frozenset({
    "/llms.txt",
    "/blog/rss.xml",
    "/blog/atom.xml",
})
_DOCS_MARKDOWN_PATH = re.compile(r"/docs/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+\.md")


def docs_kb_url_allowed(url: str) -> bool:
    """Allow read-only LiteLLM documentation KB endpoints on docs.litellm.ai."""
    parts = urlsplit(url or "")
    if (
        parts.scheme != "https"
        or parts.netloc != "docs.litellm.ai"
        or parts.query
        or parts.fragment
        or any(segment in {".", ".."} for segment in parts.path.split("/"))
    ):
        return False
    return parts.path in _DOCS_KB_PATHS or _DOCS_MARKDOWN_PATH.fullmatch(parts.path) is not None


def _validate_request(request: Request) -> None:
    """Defense in depth, not a sandbox against malicious replacement code."""
    url = urlsplit(request.full_url)
    method = request.get_method()
    if url.scheme != "https" or url.fragment or any(
        segment in {".", ".."} for segment in url.path.split("/")
    ):
        raise ValueError("Only approved HTTPS API requests are allowed")
    if url.netloc == "api.github.com":
        if url.path == "/graphql":
            allowed = _graphql_query_allowed(request)
        else:
            allowed = _github_request_allowed(method, url.path)
    elif url.netloc == "github.com":
        # OAuth code exchange only. The browser, not this bot, opens the authorize page.
        allowed = method == "POST" and url.path == "/login/oauth/access_token" and not url.query
    elif url.netloc == "docs.litellm.ai":
        allowed = (
            method == "GET"
            and not url.query
            and not request.has_header("Authorization")
            and (
                request.full_url == RELEASE_INDEX
                or release_url(request.full_url)
                or docs_kb_url_allowed(request.full_url)
            )
        )
    elif url.netloc == "discord.com":
        allowed = _discord_request_allowed(method, url.path)
    elif url.netloc == "api.typesafe.ai":
        # Jev System One decisions only. No other TypeSafe route.
        allowed = method == "POST" and url.path == "/v1/systemone" and not url.query
    else:
        allowed = False
    if not allowed:
        raise ValueError("Request destination or operation is not allowed")


class TransientAPIError(RuntimeError):
    """A temporary upstream failure; retry on the next poll."""

    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


_github_rate_lock = threading.Lock()
_github_rate_state: dict[str, float | int | None] = {"remaining": None, "reset": None}
_github_token_scopes: dict[str, frozenset[str]] = {}


def token_fingerprint(token: str) -> str:
    """Stable non-secret identifier for a token in process-local caches."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def github_token_oauth_scopes(token: str | None) -> frozenset[str] | None:
    """Return observed X-OAuth-Scopes for a classic GitHub token, or None if unknown."""
    if not token:
        return None
    fp = token_fingerprint(token)
    with _github_rate_lock:
        return _github_token_scopes.get(fp)


def reset_github_token_scopes() -> None:
    """Test helper."""
    with _github_rate_lock:
        _github_token_scopes.clear()


def reset_github_rate_limit_state() -> None:
    """Test helper."""
    with _github_rate_lock:
        _github_rate_state["remaining"] = None
        _github_rate_state["reset"] = None


def github_rate_limit_status() -> tuple[int | None, float | None]:
    """Return latest observed (X-RateLimit-Remaining, X-RateLimit-Reset epoch)."""
    with _github_rate_lock:
        rem = _github_rate_state["remaining"]
        rst = _github_rate_state["reset"]
    return (int(rem) if isinstance(rem, int) else None, float(rst) if isinstance(rst, (int, float)) else None)


def _record_github_oauth_scopes(request: Request, headers) -> None:
    if request.host != "api.github.com" or headers is None:
        return
    raw_scopes = headers.get("X-OAuth-Scopes")
    if raw_scopes is None:
        return
    auth = request.get_header("Authorization") or ""
    if not auth.lower().startswith("bearer "):
        return
    token = auth[7:].strip()
    if not token:
        return
    scopes = frozenset(part.strip().lower() for part in str(raw_scopes).split(",") if part.strip())
    fp = token_fingerprint(token)
    with _github_rate_lock:
        if len(_github_token_scopes) >= 64 and fp not in _github_token_scopes:
            _github_token_scopes.clear()
        _github_token_scopes[fp] = scopes


def _record_github_rate_headers(host: str | None, headers) -> None:
    if host != "api.github.com" or headers is None:
        return
    raw_rem = headers.get("X-RateLimit-Remaining")
    raw_reset = headers.get("X-RateLimit-Reset")
    rem = None
    rst = None
    try:
        if raw_rem is not None:
            rem = int(raw_rem)
    except (TypeError, ValueError):
        rem = None
    try:
        if raw_reset is not None:
            rst = float(raw_reset)
    except (TypeError, ValueError):
        rst = None
    if rem is None and rst is None:
        return
    with _github_rate_lock:
        if rem is not None:
            _github_rate_state["remaining"] = rem
        if rst is not None:
            _github_rate_state["reset"] = rst


def _rate_limit_delay(error: HTTPError, details: str, *, now: float | None = None) -> float | None:
    retry_after = error.headers.get("Retry-After") if error.headers is not None else None
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (ValueError, TypeError):
            pass
    if error.code == 429:
        try:
            return max(0.0, float(json.loads(details)["retry_after"]))
        except (ValueError, TypeError, KeyError):
            pass
    reset_raw = error.headers.get("X-RateLimit-Reset") if error.headers is not None else None
    if reset_raw is not None:
        try:
            current = time.time() if now is None else now
            return max(0.0, float(reset_raw) - current) + 0.5
        except (ValueError, TypeError):
            pass
    return None


def _github_json_error_summary(host: str | None, details: str) -> str:
    """Extract safe JSON error fields from a GitHub API error body for logs."""
    if host != "api.github.com" or not details:
        return ""
    try:
        parsed = json.loads(details)
    except (ValueError, TypeError):
        return ""
    if not isinstance(parsed, dict):
        return ""
    parts: list[str] = []
    msg = parsed.get("message")
    if isinstance(msg, str) and msg.strip():
        parts.append(msg.strip()[:200])
    errs = parsed.get("errors")
    if isinstance(errs, list):
        for item in errs[:3]:
            if isinstance(item, dict):
                e_type = str(item.get("type") or "").strip()
                e_msg = str(item.get("message") or "").strip()
                e_path = item.get("path")
                chunk = ": ".join(p for p in (e_type, e_msg) if p)
                if e_path:
                    chunk = f"{chunk} (path={e_path})" if chunk else f"path={e_path}"
                if chunk:
                    parts.append(chunk[:160])
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip()[:160])
    return "; ".join(parts)[:300]


def _http(
    request: Request,
    attempts: int = 2,
    *,
    timeout: float = 15.0,
    max_retry_delay: float = 60.0,
) -> tuple[int, Any, bytes]:
    _validate_request(request)
    for attempt in range(attempts):
        try:
            with _open_request(request, timeout=timeout) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise RuntimeError("API response exceeds the size limit")
                _record_github_rate_headers(request.host, response.headers)
                _record_github_oauth_scopes(request, response.headers)
                return response.status, response.headers, body
        except HTTPError as error:
            if error.code == 304:
                _record_github_rate_headers(request.host, error.headers)
                _record_github_oauth_scopes(request, error.headers)
                error.close()
                return 304, error.headers, b""
            details = error.read(1024).decode("utf-8", errors="replace")
            _record_github_rate_headers(request.host, error.headers)
            _record_github_oauth_scopes(request, error.headers)
            error.close()
            has_retry_after = bool(error.headers and error.headers.get("Retry-After"))
            github_rate_limited = error.code == 403 and (
                (error.headers and error.headers.get("X-RateLimit-Remaining") == "0")
                or has_retry_after
            )
            retryable = error.code in _RETRYABLE_STATUS or github_rate_limited
            delay = min(max_retry_delay, float(1 << attempt)) if error.code in {500, 502, 503, 504} else None
            if error.code == 429 or github_rate_limited:
                delay = _rate_limit_delay(error, details)
            if (
                delay is not None and math.isfinite(delay) and 0 <= delay <= max_retry_delay
                and attempt + 1 < attempts
            ):
                time.sleep(delay)
                continue
            message = f"{request.host} returned HTTP {error.code}"
            gh_detail = _github_json_error_summary(request.host, details)
            if retryable:
                exc: Exception = TransientAPIError(message, retry_after=delay)
            else:
                exc = RuntimeError(message)
            if gh_detail:
                exc.github_error_detail = gh_detail
            raise exc from error
        except OSError as error:
            if attempt + 1 < attempts:
                time.sleep(1)
                continue
            raise TransientAPIError(f"Could not reach {request.host}: {error}") from error
    raise AssertionError("unreachable")


def _request_json(
    request: Request,
    *,
    attempts: int = 2,
    timeout: float = 15.0,
    max_retry_delay: float = 60.0,
) -> Any:
    _status, _headers, body = _http(
        request,
        attempts=attempts,
        timeout=timeout,
        max_retry_delay=max_retry_delay,
    )
    return json.loads(body) if body else None


_CONDITIONAL_CACHE_MAX_ENTRIES = 64
_CONDITIONAL_CACHE_MAX_BYTES = 4 * 1024 * 1024
_CONDITIONAL_CACHE_MAX_ITEM_BYTES = 1 * 1024 * 1024
_conditional_cache_lock = threading.Lock()
_conditional_cache: OrderedDict[str, tuple[str, bytes]] = OrderedDict()


def _conditional_cache_total_bytes() -> int:
    return sum(len(entry[1]) for entry in _conditional_cache.values())


def conditional_get(url: str, headers: dict[str, str]) -> bytes:
    with _conditional_cache_lock:
        cached = _conditional_cache.get(url)
        if cached is not None:
            _conditional_cache.move_to_end(url)
    if cached:
        headers = {**headers, "If-None-Match": cached[0]}
    status, response_headers, body = _http(Request(url, headers=headers))
    if status == 304 and cached:
        return cached[1]
    etag = response_headers.get("ETag")
    with _conditional_cache_lock:
        if etag and len(body) <= _CONDITIONAL_CACHE_MAX_ITEM_BYTES:
            _conditional_cache[url] = (etag, body)
            _conditional_cache.move_to_end(url)
            while (
                len(_conditional_cache) > _CONDITIONAL_CACHE_MAX_ENTRIES
                or _conditional_cache_total_bytes() > _CONDITIONAL_CACHE_MAX_BYTES
            ) and len(_conditional_cache) > 1:
                _conditional_cache.popitem(last=False)
        else:
            _conditional_cache.pop(url, None)
    return body


def _discord_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bot {token}",
        "User-Agent": "DiscordBot (https://github.com/BerriAI/litellm, 2.0.0)",
    }


def fetch_channel_messages(
    channel_id: str, token: str, after: str | None = None
) -> Iterator[dict[str, Any]]:
    """Walk history newest-first, stopping at the saved message checkpoint.

    Use `before` pagination, not an `after` query whose ordering could skip
    messages when more than one page arrives between polls.
    """
    before = None
    while True:
        params = {"limit": "100"}
        if before:
            params["before"] = before
        messages = _request_json(
            Request(
                f"{DISCORD_API}/channels/{channel_id}/messages?{urlencode(params)}",
                headers=_discord_headers(token),
            ),
            attempts=3,
        )
        if not isinstance(messages, list):
            raise RuntimeError("Discord returned an unexpected messages response")
        if not messages:
            return
        oldest = min(int(message["id"]) for message in messages)
        if before is not None and oldest >= int(before):
            raise RuntimeError("Discord history pagination did not advance")
        for message in messages:
            if after is None or int(message["id"]) > int(after):
                yield message
        if (after is not None and oldest <= int(after)) or len(messages) < 100:
            return
        before = str(oldest)


def fetch_pull_request(repository: str, number: int, token: str | None) -> dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "litellm-contributor-discord-bot",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    pull = json.loads(conditional_get(f"{GITHUB_API}/repos/{repository}/pulls/{number}", headers))
    if (
        not isinstance(pull, dict)
        or pull.get("number") != number
        or not isinstance(pull.get("merged"), bool)
        or not isinstance(pull.get("user"), dict)
        or not isinstance(pull["user"].get("login"), str)
    ):
        raise RuntimeError("GitHub returned an unexpected pull-request response")
    return pull


def fetch_release_entries() -> dict:
    return parse_release_index(conditional_get(RELEASE_INDEX, {}).decode("utf-8"))


def fetch_release_prs(url: str, repository: str) -> list[int]:
    if release_url(url) != url:
        raise ValueError("Only official LiteLLM release-note URLs are allowed")
    return parse_new_contributors(conditional_get(url, {}).decode("utf-8"), repository)


def fetch_docs_text(url: str) -> str:
    """Fetch a read-only LiteLLM docs KB resource (llms.txt, blog RSS, or .md doc)."""
    if not docs_kb_url_allowed(url):
        raise ValueError("Only approved docs.litellm.ai knowledge-base URLs are allowed")
    return conditional_get(url, {"User-Agent": "litellm-contributor-discord-bot"}).decode("utf-8", errors="replace")


def fetch_recent_releases(
    repository: str,
    token: str | None = None,
    *,
    limit: int = 10,
) -> list[dict]:
    """Fetch recent GitHub releases for ``repository`` (read-only)."""
    per_page = max(1, min(int(limit), 30))
    headers = github_headers(token)
    raw = conditional_get(f"{GITHUB_API}/repos/{repository}/releases?per_page={per_page}", headers)
    data = json.loads(raw)
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def github_headers(token: str | None, *, accept: str | None = None) -> dict[str, str]:
    headers = {
        "Accept": accept or "application/vnd.github+json",
        "User-Agent": "litellm-contributor-discord-bot",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def wait_for_github_budget(headers, *, now: float | None = None, sleep=time.sleep) -> None:
    """Sleep when a GitHub response says the remaining budget is almost gone."""
    raw = headers.get("X-RateLimit-Remaining") if headers is not None else None
    if raw is None:
        return
    try:
        remaining = int(raw)
    except (TypeError, ValueError):
        return
    if remaining >= 5:
        return
    reset_raw = headers.get("X-RateLimit-Reset")
    current = time.time() if now is None else now
    try:
        reset = float(reset_raw)
    except (TypeError, ValueError):
        reset = current + 2
    delay = reset - current
    if not math.isfinite(delay):
        return
    delay = min(max(delay, 0.0), 90.0) + 0.25
    logging.info("GitHub rate limit has %s requests left; waiting %.1fs", remaining, delay)
    sleep(delay)


def github_get_json(
    url: str,
    token: str | None,
    *,
    pace: bool = False,
    attempts: int = 2,
    timeout: float = 15.0,
    max_retry_delay: float = 60.0,
    accept: str | None = None,
):
    status, headers, body = _http(
        Request(url, headers=github_headers(token, accept=accept)),
        attempts=attempts,
        timeout=timeout,
        max_retry_delay=max_retry_delay,
    )
    if status != 200:
        snippet = ""
        if body:
            raw_text = body.decode("utf-8", errors="replace") if isinstance(body, (bytes, bytearray)) else str(body)
            snippet = " ".join(raw_text.split())[:300]
        if snippet:
            logging.warning("GitHub GET %s returned HTTP %s: %s", urlsplit(url).path, status, snippet)
            raise RuntimeError(f"GitHub returned HTTP {status}: {snippet}")
        raise RuntimeError(f"GitHub returned HTTP {status}")
    if pace:
        wait_for_github_budget(headers)
    return json.loads(body) if body else None


def _clean_path(path: object) -> str:
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
        raise RuntimeError("GitHub returned an unexpected file path")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise RuntimeError("GitHub returned an unexpected file path")
    return path


def fetch_pull_files(repository: str, number: int, token: str | None) -> list[str]:
    """Changed paths for a pull request, paginated and rate-limit aware."""
    files: list[str] = []
    page = 1
    while page <= 30:
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/files?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list):
            raise RuntimeError("GitHub returned an unexpected files response")
        for item in payload:
            if not isinstance(item, dict):
                raise RuntimeError("GitHub returned an unexpected files response")
            files.append(_clean_path(item.get("filename")))
        if len(payload) < 100:
            return files
        page += 1
    raise RuntimeError("Pull request file list is too large")


def fetch_pull_files_detail(repository: str, number: int, token: str | None) -> list[dict[str, Any]]:
    """Changed file objects (with patches and counts) for a pull request, read-only."""
    files: list[dict[str, Any]] = []
    page = 1
    while page <= 5:
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/files?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list):
            raise RuntimeError("GitHub returned an unexpected files response")
        for item in payload:
            if isinstance(item, dict):
                files.append(item)
        if len(payload) < 100:
            return files
        page += 1
    return files


def fetch_commit(
    repository: str,
    sha: str,
    token: str | None,
) -> dict[str, Any]:
    """Fetch one commit object by full or 7+ char short SHA (read-only GET)."""
    clean = (sha or "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", clean):
        raise ValueError("Commit lookup requires a 7-to-40 character hex SHA")
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}/commits/{clean}",
        token,
        pace=True,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected commit response")
    return payload


def fetch_issue(repository: str, number: int, token: str | None) -> dict[str, Any]:
    """Fetch one GitHub issue by number (read-only, rate-limit paced)."""
    if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
        raise ValueError("Issue lookup requires a positive integer number")
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}/issues/{number}",
        token,
        pace=True,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected issue response")
    return payload


def fetch_repository_info(repository: str, token: str | None) -> dict[str, Any]:
    """Fetch read-only repository metadata (owner, fork parent, etc.)."""
    if not re.fullmatch(_OWNER_REPO, repository or ""):
        raise ValueError("Repository lookup requires owner/repo format")
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}",
        token,
        pace=True,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected repository response")
    return payload


def fetch_user_profile(login: str, token: str | None) -> dict[str, Any]:
    """Fetch read-only public GitHub user profile by login."""
    clean = (login or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9-]+", clean):
        raise ValueError("Unexpected GitHub login")
    payload = github_get_json(
        f"{GITHUB_API}/users/{clean}",
        token,
        pace=True,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected user response")
    return payload


def fetch_user_repos(login: str, token: str | None, *, per_page: int = 50) -> list[dict[str, Any]]:
    """Fetch public repositories for a GitHub user (read-only, rate-limit paced)."""
    clean = (login or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9-]+", clean):
        raise ValueError("Unexpected GitHub login")
    bounded = max(1, min(int(per_page), 100))
    payload = github_get_json(
        f"{GITHUB_API}/users/{clean}/repos?per_page={bounded}&sort=updated",
        token,
        pace=True,
    )
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def fetch_gist(gist_id: str, token: str | None) -> dict[str, Any]:
    """Fetch read-only metadata for a public GitHub gist."""
    clean = (gist_id or "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{8,64}", clean):
        raise ValueError("Unexpected GitHub gist ID")
    payload = github_get_json(
        f"{GITHUB_API}/gists/{clean}",
        token,
        pace=True,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected gist response")
    return payload


def fetch_pull_commits(
    repository: str,
    number: int,
    token: str | None,
) -> list[dict[str, Any]]:
    """List commits on a pull request (read-only GET)."""
    commits: list[dict[str, Any]] = []
    page = 1
    while page <= 5:
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/commits?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list):
            raise RuntimeError("GitHub returned an unexpected pull commits response")
        for item in payload:
            if isinstance(item, dict):
                commits.append(item)
        if len(payload) < 100:
            return commits
        page += 1
    return commits


def resolve_commit_sha(
    repository: str,
    sha: str,
    token: str | None,
    *,
    pr_number: int = 0,
) -> str:
    """Expand a 7-39 char short SHA to its 40-char commit SHA via read-only GitHub APIs."""
    clean = (sha or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{40}", clean):
        return clean
    if not re.fullmatch(r"[0-9a-f]{7,39}", clean):
        raise ValueError(f"Commit SHA must be 7-40 hex characters (got {sha!r})")
    try:
        commit_obj = fetch_commit(repository, clean, token)
        full = str(commit_obj.get("sha") or "").strip().lower()
        if re.fullmatch(r"[0-9a-f]{40}", full):
            return full
    except Exception:
        pass
    if pr_number > 0:
        for item in fetch_pull_commits(repository, pr_number, token):
            full = str(item.get("sha") or "").strip().lower()
            if full.startswith(clean) and re.fullmatch(r"[0-9a-f]{40}", full):
                return full
    raise ValueError(f"Could not expand short commit SHA {clean!r} for {repository}")


def fetch_commit_compare(
    repository: str,
    base_sha: str,
    head_sha: str,
    token: str | None,
) -> dict[str, Any]:
    """Compare two 40-char commit SHAs on GitHub (read-only GET)."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", base_sha or "") or not re.fullmatch(
        r"[0-9a-fA-F]{40}", head_sha or ""
    ):
        raise ValueError("Compare requires 40-character commit SHAs")
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}/compare/{base_sha}...{head_sha}",
        token,
        pace=True,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected compare response")
    return payload


def fetch_release_compare(
    repository: str,
    base_ref: str,
    head_ref: str,
    token: str | None,
) -> dict[str, Any]:
    """Compare two semver release tags or 40-char commit SHAs on GitHub (read-only GET, ETag-cached)."""
    base = (base_ref or "").strip()
    head = (head_ref or "").strip()
    if not _COMPARE_REF_RE.fullmatch(base) or not _COMPARE_REF_RE.fullmatch(head):
        raise ValueError("Release compare requires semver release tags or 40-character commit SHAs")
    raw = conditional_get(
        f"{GITHUB_API}/repos/{repository}/compare/{base}...{head}",
        github_headers(token),
    )
    payload = json.loads(raw) if raw else None
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected compare response")
    return payload


def fetch_pull_diff(repository: str, number: int, token: str | None) -> str:
    """Unified diff for a pull request. Same read URL as the pull, with the diff media type."""
    headers = github_headers(token)
    headers["Accept"] = "application/vnd.github.diff"
    status, _headers, body = _http(Request(f"{GITHUB_API}/repos/{repository}/pulls/{number}", headers=headers))
    if status != 200:
        raise RuntimeError(f"GitHub returned HTTP {status}")
    text = body.decode("utf-8", errors="replace")
    if text.lstrip().startswith("{"):
        raise RuntimeError("GitHub did not return a diff")
    return text


def github_graphql(
    token: str | None,
    query: str,
    variables: dict[str, Any],
    *,
    timeout: float = 15.0,
    attempts: int = 2,
    max_retry_delay: float = 5.0,
) -> Any:
    """One GraphQL call (read-only queries or Projects v2 board mutations)."""
    payload = _request_json(
        Request(
            f"{GITHUB_API}/graphql",
            data=json.dumps({"query": query, "variables": variables}).encode("utf-8"),
            method="POST",
            headers={**github_headers(token), "Content-Type": "application/json"},
        ),
        attempts=attempts,
        timeout=timeout,
        max_retry_delay=max_retry_delay,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected GraphQL response")
    return payload


def fetch_pull_reviews(repository: str, number: int, token: str | None) -> list[dict[str, Any]]:
    reviews: list[dict[str, Any]] = []
    page = 1
    while page <= 10:
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/reviews?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
            raise RuntimeError("GitHub returned an unexpected reviews response")
        reviews.extend(payload)
        if len(payload) < 100:
            return reviews
        page += 1
    return reviews


def fetch_open_pulls_for_author(repository: str, author: str, token: str | None) -> tuple[list[dict[str, Any]], int]:
    """Open pull requests authored by ``author``. Returns ``(items, total_count)``."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", author):
        raise ValueError("Unexpected GitHub login")
    _pace_github_search(token)
    params = urlencode({
        "q": f"repo:{repository} is:pr is:open author:{author}",
        "per_page": 20,
        "page": 1,
    })
    payload = _request_json(Request(
        f"{GITHUB_API}/search/issues?{params}",
        headers=github_headers(token),
    ))
    if (not isinstance(payload, dict) or payload.get("incomplete_results") is not False
            or not isinstance(payload.get("total_count"), int)
            or not isinstance(payload.get("items"), list)):
        raise TransientAPIError("GitHub search is incomplete")
    items = []
    for item in payload["items"]:
        number = item.get("number") if isinstance(item, dict) else None
        title = item.get("title") if isinstance(item, dict) else None
        if not isinstance(number, int) or number <= 0 or not isinstance(title, str):
            raise RuntimeError("Unexpected GitHub search result")
        items.append({"number": number, "title": title})
    return items, payload["total_count"]


def exchange_github_oauth(client_id: str, client_secret: str, code: str, redirect_uri: str) -> str:
    """Trade an OAuth code for a user access token. The token is not logged or stored."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{8,200}", code):
        raise ValueError("Unexpected GitHub OAuth code")
    payload = _request_json(Request(
        "https://github.com/login/oauth/access_token",
        data=json.dumps({
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
        }).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "litellm-contributor-discord-bot",
        },
    ))
    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise RuntimeError("GitHub OAuth token exchange was declined")
    return token


def fetch_github_user(access_token: str) -> dict[str, Any]:
    """Identity for an OAuth access token. Callers must discard the token afterwards."""
    user = github_get_json(f"{GITHUB_API}/user", access_token)
    login = user.get("login") if isinstance(user, dict) else None
    user_id = user.get("id") if isinstance(user, dict) else None
    if (not isinstance(user, dict) or user.get("type") != "User"
            or not isinstance(login, str) or not re.fullmatch(r"[A-Za-z0-9-]+", login)
            or not isinstance(user_id, int) or user_id <= 0):
        raise RuntimeError("GitHub OAuth did not return a user account")
    return {"login": login, "id": user_id}


def add_member_role(guild_id: str, user_id: str, role_id: str, token: str) -> None:
    status, _headers, _body = _http(Request(
        f"{DISCORD_API}/guilds/{guild_id}/members/{user_id}/roles/{role_id}",
        data=b"",
        method="PUT",
        headers=_discord_headers(token),
    ))
    if status != 204:
        raise RuntimeError(f"discord.com returned HTTP {status}")


def remove_member_role(guild_id: str, user_id: str, role_id: str, token: str) -> None:
    status, _headers, _body = _http(Request(
        f"{DISCORD_API}/guilds/{guild_id}/members/{user_id}/roles/{role_id}",
        method="DELETE",
        headers=_discord_headers(token),
    ))
    if status != 204:
        raise RuntimeError(f"discord.com returned HTTP {status}")


def register_guild_commands(application_id: str, guild_id: str, token: str, commands: list[dict[str, Any]]) -> None:
    response = _request_json(Request(
        f"{DISCORD_API}/applications/{application_id}/guilds/{guild_id}/commands",
        data=json.dumps(commands).encode("utf-8"),
        method="PUT",
        headers={**_discord_headers(token), "Content-Type": "application/json"},
    ))
    if not isinstance(response, list):
        raise RuntimeError("Discord did not accept the slash command list")


def _encode_multipart(
    message: dict[str, Any],
    files: list[tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    """Encode a Discord webhook payload + attachments as multipart/form-data (stdlib only)."""
    boundary = f"aria-{hashlib.sha256(f'{time.time_ns()}'.encode()).hexdigest()[:24]}"
    attachments = []
    file_parts: list[bytes] = []
    for idx, (raw_name, content, content_type) in enumerate(files):
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw_name or f"file_{idx}.txt")).strip("._") or f"file_{idx}.txt"
        safe_type = re.sub(r"[\r\n\"']+", "", content_type or "application/octet-stream").strip() or "application/octet-stream"
        attachments.append({"id": idx, "filename": safe_name})
        file_parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files[{idx}]"; filename="{safe_name}"\r\n'
            f"Content-Type: {safe_type}\r\n\r\n".encode("utf-8")
            + bytes(content)
            + b"\r\n"
        )
    payload_obj = {**message, "attachments": attachments}
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="payload_json"\r\n'
        "Content-Type: application/json\r\n\r\n".encode("utf-8")
        + json.dumps(payload_obj).encode("utf-8")
        + b"\r\n"
        + b"".join(file_parts)
        + f"--{boundary}--\r\n".encode("utf-8")
    )
    return body, f"multipart/form-data; boundary={boundary}"


def edit_original_interaction(
    application_id: str,
    interaction_token: str,
    message: dict[str, Any],
    *,
    files: list[tuple[str, bytes, str]] | None = None,
) -> dict[str, Any]:
    """Finish a deferred slash command. Uses the interaction token, not the bot token."""
    payload = _interaction_message(application_id, interaction_token, message)
    return _retry_interaction_404(lambda: _edit_original(application_id, interaction_token, payload, files=files))


def post_interaction_followup(
    application_id: str,
    interaction_token: str,
    message: dict[str, Any],
    *,
    files: list[tuple[str, bytes, str]] | None = None,
) -> dict[str, Any]:
    """Send an additional chunk for a deferred slash command."""
    payload = _interaction_message(application_id, interaction_token, message)
    return _retry_interaction_404(lambda: _post_followup(application_id, interaction_token, payload, files=files))


def _interaction_message(application_id: str, interaction_token: str, message: dict[str, Any]) -> dict[str, Any]:
    if not is_discord_id(application_id) or not re.fullmatch(_INTERACTION_TOKEN, interaction_token):
        raise ValueError("Unexpected interaction token")
    mentions = message.get("allowed_mentions") or {}
    users = mentions.get("users", [])
    if not isinstance(users, list) or any(not is_discord_id(user_id) for user_id in users):
        raise ValueError("Only explicit Discord user IDs may be mentioned")
    return {**message, "allowed_mentions": {"parse": [], "users": users}}


def _retry_interaction_404(action):
    for delay in (0.4, 0.8):
        try:
            return action()
        except RuntimeError as error:
            if "HTTP 404" not in str(error):
                raise
            # Discord may not have recorded the deferred response yet.
            time.sleep(delay)
    return action()


def _edit_original(
    application_id: str,
    interaction_token: str,
    message: dict[str, Any],
    *,
    files: list[tuple[str, bytes, str]] | None = None,
) -> dict[str, Any]:
    if files:
        data, content_type = _encode_multipart(message, files)
    else:
        data = json.dumps(message).encode("utf-8")
        content_type = "application/json"
    response = _request_json(Request(
        f"{DISCORD_API}/webhooks/{application_id}/{interaction_token}/messages/@original",
        data=data,
        method="PATCH",
        headers={"Content-Type": content_type, "User-Agent": "litellm-contributor-discord-bot"},
    ))
    if not isinstance(response, dict) or not is_discord_id(response.get("id")):
        raise RuntimeError("Discord did not return an interaction follow-up")
    return response


def _post_followup(
    application_id: str,
    interaction_token: str,
    message: dict[str, Any],
    *,
    files: list[tuple[str, bytes, str]] | None = None,
) -> dict[str, Any]:
    if files:
        data, content_type = _encode_multipart(message, files)
    else:
        data = json.dumps(message).encode("utf-8")
        content_type = "application/json"
    response = _request_json(Request(
        f"{DISCORD_API}/webhooks/{application_id}/{interaction_token}",
        data=data,
        method="POST",
        headers={"Content-Type": content_type, "User-Agent": "litellm-contributor-discord-bot"},
    ))
    if not isinstance(response, dict) or not is_discord_id(response.get("id")):
        raise RuntimeError("Discord did not return an interaction follow-up")
    return response


def post_issue_comment(repository: str, number: int, token: str, body: str) -> dict[str, Any]:
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required to comment on pull requests")
    response = _request_json(Request(
        f"{GITHUB_API}/repos/{repository}/issues/{number}/comments",
        data=json.dumps({"body": body}).encode("utf-8"),
        method="POST",
        headers={**github_headers(token), "Content-Type": "application/json"},
    ))
    if not isinstance(response, dict) or not isinstance(response.get("id"), int):
        raise RuntimeError("GitHub did not return a comment receipt")
    return response


def _pace_github_search(token: str | None) -> None:
    global _last_search_request
    delay = (2.1 if token else 6.1) - (time.monotonic() - _last_search_request)
    if delay > 0:
        time.sleep(delay)
    _last_search_request = time.monotonic()


def fetch_merged_numbers(
    repository: str,
    start,
    end,
    token: str | None,
    author: str | None = None,
    *,
    base_branch: str | None = "main",
) -> set[int]:
    """Search is discovery only; each selected PR is verified through /pulls/N.

    Split large windows to avoid GitHub search's 1,000-result truncation.
    Search ranges are inclusive; exact [start,end) checks happen on PR data.
    ``author`` limits discovery to one GitHub login (used when somebody links).
    """
    if author is not None and not re.fullmatch(r"[A-Za-z0-9-]+", author):
        raise ValueError("Unexpected GitHub login")
    clean_base = (base_branch or "").strip()
    if clean_base and not re.fullmatch(r"[A-Za-z0-9_./-]{1,120}", clean_base):
        raise ValueError("Unexpected base branch")
    base_query = f" base:{clean_base}" if clean_base else ""
    author_query = f" author:{author}" if author else ""
    found = set()
    page, total = 1, None
    while True:
        params = urlencode({
            "q": f"repo:{repository} is:pr is:merged{base_query}{author_query} merged:{iso(start)}..{iso(end)}",
            "per_page": 100,
            "page": page,
        })
        # Search has a separate 10/min anonymous (30/min authenticated) budget.
        # Pace across recursive windows too, or >1,000 results can hit the same
        # rate limit on every restart before ever completing discovery.
        _pace_github_search(token)
        payload = _request_json(Request(
            f"{GITHUB_API}/search/issues?{params}",
            headers=github_headers(token),
        ))
        if (not isinstance(payload, dict) or payload.get("incomplete_results") is not False
                or not isinstance(payload.get("total_count"), int)
                or not isinstance(payload.get("items"), list)):
            raise TransientAPIError("GitHub search is incomplete; roundup deferred")
        if total is None:
            total = payload["total_count"]
        if payload["total_count"] >= 1000:
            logging.warning(
                "GitHub merged PR search window %s..%s for %s hit %d results (>=1000 cap); splitting",
                iso(start),
                iso(end),
                repository,
                payload["total_count"],
            )
        if payload["total_count"] > 1000:
            if (end - start).total_seconds() < 4:
                raise RuntimeError("Too many merged PRs in a one-second search window")
            midpoint = parse_time(iso(start + (end - start) / 2))
            return (
                fetch_merged_numbers(repository, start, midpoint, token, author, base_branch=base_branch)
                | fetch_merged_numbers(repository, midpoint, end, token, author, base_branch=base_branch)
            )
        items = payload["items"]
        for item in items:
            number = item.get("number")
            if (not isinstance(number, int) or number <= 0
                    or (item.get("pull_request") or {}).get("url")
                    != f"{GITHUB_API}/repos/{repository}/pulls/{number}"):
                raise RuntimeError("Unexpected GitHub search result")
            found.add(number)
        if page * 100 >= max(total, payload["total_count"]):
            if len(found) < max(total, payload["total_count"]):
                raise TransientAPIError("GitHub search changed during pagination; retrying later")
            return found
        if not items:
            raise TransientAPIError("GitHub search ended before all results were read")
        page += 1


def fetch_author_merged_count(
    repository: str,
    author: str,
    token: str | None,
    *,
    timeout: float = 15.0,
    base_branch: str | None = "main",
) -> int:
    """Return an author's lifetime merged PR total_count via a single GitHub search call."""
    if not author or not re.fullmatch(r"[A-Za-z0-9-]+", author):
        raise ValueError("Unexpected GitHub login")
    clean_base = (base_branch or "").strip()
    if clean_base and not re.fullmatch(r"[A-Za-z0-9_./-]{1,120}", clean_base):
        raise ValueError("Unexpected base branch")
    base_query = f" base:{clean_base}" if clean_base else ""
    params = urlencode({
        "q": f"repo:{repository} is:pr is:merged{base_query} author:{author}",
        "per_page": 1,
    })
    _pace_github_search(token)
    payload = _request_json(
        Request(
            f"{GITHUB_API}/search/issues?{params}",
            headers=github_headers(token),
        ),
        attempts=2,
        timeout=timeout,
        max_retry_delay=5.0,
    )
    if (
        not isinstance(payload, dict)
        or payload.get("incomplete_results") is True
        or not isinstance(payload.get("total_count"), int)
        or payload["total_count"] < 0
    ):
        raise TransientAPIError("GitHub search returned an incomplete author merged count")
    return int(payload["total_count"])


def fetch_recent_messages(
    channel_id: str,
    token: str,
    limit: int = 20,
    *,
    timeout: float = 15.0,
    attempts: int = 2,
    max_retry_delay: float = 10.0,
) -> list[dict[str, Any]]:
    """Newest messages in a channel or thread. One page, no history backfill."""
    if not is_discord_id(channel_id) or not 1 <= limit <= 100:
        raise ValueError("Unexpected Discord channel id")
    messages = _request_json(
        Request(
            f"{DISCORD_API}/channels/{channel_id}/messages?limit={limit}",
            headers=_discord_headers(token),
        ),
        attempts=attempts,
        timeout=timeout,
        max_retry_delay=max_retry_delay,
    )
    if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
        raise RuntimeError("Discord returned an unexpected messages response")
    return messages


def edit_message(
    channel_id: str,
    message_id: str,
    token: str,
    content: str,
    *,
    mention_roles: list[str] | None = None,
    mention_users: list[str] | None = None,
) -> dict[str, Any]:
    """Edit one message the bot sent. Role pings still require mention_roles."""
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        raise ValueError("Unexpected Discord message id")
    users = list(mention_users or [])
    roles = list(mention_roles or [])
    if any(not is_discord_id(user_id) for user_id in users) or len(users) > 10:
        raise ValueError("Only explicit Discord user IDs may be mentioned")
    if len(roles) > 1 or any(not is_discord_id(role_id) for role_id in roles):
        raise ValueError("Only one explicit Discord role ID may be mentioned")
    allowed: dict[str, Any] = {"parse": [], "users": users}
    if roles:
        allowed["roles"] = roles
    response = _request_json(Request(
        f"{DISCORD_API}/channels/{channel_id}/messages/{message_id}",
        data=json.dumps({"content": content, "allowed_mentions": allowed}).encode("utf-8"),
        method="PATCH",
        headers={**_discord_headers(token), "Content-Type": "application/json"},
    ))
    if not isinstance(response, dict) or response.get("id") != message_id:
        raise RuntimeError("Discord did not return an edited message")
    return response


def fetch_latest_message_id(channel_id: str, token: str) -> str | None:
    """The newest message id, or None when the channel is empty. Does not page history."""
    messages = _request_json(
        Request(
            f"{DISCORD_API}/channels/{channel_id}/messages?limit=1",
            headers=_discord_headers(token),
        ),
        attempts=3,
    )
    if not isinstance(messages, list):
        raise RuntimeError("Discord returned an unexpected messages response")
    if not messages:
        return None
    message_id = messages[0].get("id") if isinstance(messages[0], dict) else None
    if not is_discord_id(message_id):
        raise RuntimeError("Discord returned an unexpected messages response")
    return message_id


def fetch_message(channel_id: str, message_id: str, token: str) -> dict[str, Any]:
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        raise ValueError("Unexpected Discord message id")
    message = _request_json(Request(
        f"{DISCORD_API}/channels/{channel_id}/messages/{message_id}",
        headers=_discord_headers(token),
    ))
    if not isinstance(message, dict) or message.get("id") != message_id:
        raise RuntimeError("Discord returned an unexpected message response")
    return message


def start_public_thread(channel_id: str, message_id: str, token: str, name: str) -> dict[str, Any]:
    """Start one public thread on a message. Reuse the thread if that message already has one."""
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        raise ValueError("Thread requires Discord channel and message IDs")
    cleaned = re.sub(r"\s+", " ", name).strip()[:100] or "pr review"
    last_error: RuntimeError | None = None
    for duration in (1440, 60):
        try:
            response = _request_json(Request(
                f"{DISCORD_API}/channels/{channel_id}/messages/{message_id}/threads",
                data=json.dumps({"name": cleaned, "auto_archive_duration": duration}).encode("utf-8"),
                method="POST",
                headers={**_discord_headers(token), "Content-Type": "application/json"},
            ))
        except RuntimeError as error:
            last_error = error
            if "HTTP 400" not in str(error):
                raise
            existing = _thread_on_message(channel_id, message_id, token)
            if existing:
                return existing
            continue
        if not isinstance(response, dict) or not is_discord_id(response.get("id")):
            raise RuntimeError("Discord did not return a thread")
        return response
    if last_error:
        raise last_error
    raise RuntimeError("Discord did not return a thread")


def _thread_on_message(channel_id: str, message_id: str, token: str) -> dict[str, Any] | None:
    try:
        message = fetch_message(channel_id, message_id, token)
    except (RuntimeError, TransientAPIError, ValueError):
        return None
    thread = message.get("thread")
    if isinstance(thread, dict) and is_discord_id(thread.get("id")):
        return thread
    return None


def fetch_channel(channel_id: str, token: str) -> dict[str, Any]:
    channel = _request_json(Request(
        f"{DISCORD_API}/channels/{channel_id}",
        headers=_discord_headers(token),
    ))
    if not isinstance(channel, dict) or channel.get("id") != channel_id:
        raise RuntimeError("Discord returned an unexpected channel response")
    return channel


def fetch_guild_channels(guild_id: str, token: str) -> list[dict[str, Any]]:
    """List channels in a Discord guild over REST."""
    if not is_discord_id(guild_id):
        raise ValueError("Unexpected Discord guild ID")
    channels = _request_json(Request(
        f"{DISCORD_API}/guilds/{guild_id}/channels",
        headers=_discord_headers(token),
    ))
    if not isinstance(channels, list):
        return []
    return [item for item in channels if isinstance(item, dict)]


def fetch_guild_members(
    guild_id: str,
    token: str,
    *,
    max_pages: int = 50,
) -> list[dict[str, Any]]:
    """List guild members over Discord REST (1,000 per page).

    Works whenever Server Members Intent is enabled in the Discord Developer
    Portal, even if the gateway client connected without intents.members or the
    interaction arrived over HTTP with no gateway guild object.
    """
    if not is_discord_id(guild_id):
        raise ValueError("Unexpected Discord guild ID")
    collected: list[dict[str, Any]] = []
    after = "0"
    for _page in range(max_pages):
        params = urlencode({"limit": 1000, "after": after})
        batch = _request_json(Request(
            f"{DISCORD_API}/guilds/{guild_id}/members?{params}",
            headers=_discord_headers(token),
        ))
        if not isinstance(batch, list) or not batch:
            break
        last_id = None
        for item in batch:
            if not isinstance(item, dict):
                continue
            collected.append(item)
            user = item.get("user") if isinstance(item.get("user"), dict) else {}
            uid = user.get("id")
            if isinstance(uid, str) and is_discord_id(uid):
                last_id = uid
        if len(batch) < 1000 or not last_id or last_id == after:
            break
        after = last_id
    return collected


def search_guild_members(
    guild_id: str,
    query: str,
    token: str,
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search guild members by username/nickname prefix over REST (no members intent needed)."""
    if not is_discord_id(guild_id):
        raise ValueError("Unexpected Discord guild ID")
    cleaned = (query or "").strip()
    if not cleaned:
        return []
    bounded = max(1, min(int(limit), 100))
    params = urlencode({"query": cleaned[:32], "limit": bounded})
    payload = _request_json(Request(
        f"{DISCORD_API}/guilds/{guild_id}/members/search?{params}",
        headers=_discord_headers(token),
    ))
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def discord_get_guild_member(
    guild_id: str,
    user_id: str,
    token: str,
    *,
    timeout: float = 15.0,
) -> tuple[dict[str, Any] | None, bool]:
    """Read-only lookup of one guild member via ``GET /guilds/{guild_id}/members/{user_id}``.

    Returns ``(member_dict, False)`` when found in the guild, ``(None, True)`` on
    HTTP 404 (user is not in the guild / left server), and ``(None, False)`` on
    other non-retryable client errors. Re-raises ``TransientAPIError`` on 429/5xx.
    """
    if not is_discord_id(guild_id) or not is_discord_id(user_id):
        raise ValueError("Unexpected Discord guild or user ID")
    try:
        payload = _request_json(
            Request(
                f"{DISCORD_API}/guilds/{guild_id}/members/{user_id}",
                headers=_discord_headers(token),
            ),
            attempts=1,
            timeout=timeout,
            max_retry_delay=5.0,
        )
    except RuntimeError as err:
        cause = err.__cause__
        if isinstance(cause, HTTPError) and cause.code == 404:
            return None, True
        if "HTTP 404" in str(err):
            return None, True
        return None, False
    return (payload, False) if isinstance(payload, dict) else (None, False)


def discord_get_user(
    user_id: str,
    token: str,
    *,
    timeout: float = 15.0,
) -> dict[str, Any] | None:
    """Read-only lookup of a Discord user via ``GET /users/{user_id}``.

    Used as a fallback when a user has left the guild so we can still display
    their username with a ``left server`` tag. Returns ``None`` on 404/4xx and
    re-raises ``TransientAPIError`` on 429/5xx.
    """
    if not is_discord_id(user_id):
        raise ValueError("Unexpected Discord user ID")
    try:
        payload = _request_json(
            Request(
                f"{DISCORD_API}/users/{user_id}",
                headers=_discord_headers(token),
            ),
            attempts=1,
            timeout=timeout,
            max_retry_delay=5.0,
        )
    except RuntimeError:
        return None
    return payload if isinstance(payload, dict) else None


def search_guild_messages(
    guild_id: str,
    content: str = "",
    token: str = "",
    *,
    author_id: str | None = None,
    min_id: str | None = None,
    offset: int = 0,
    max_202_retries: int = 6,
    timeout: float = 15.0,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """Search guild messages via GET /guilds/{id}/messages/search.

    Supports filtering by ``content``, ``author_id``, and/or ``min_id`` (at least
    one of ``content`` or ``author_id`` is required). Handles HTTP 202 (Discord
    search index still building) with ``retry_after`` and bounds offset to 9975.
    """
    if not is_discord_id(guild_id):
        raise ValueError("Unexpected Discord guild ID")
    cleaned = (content or "").strip()
    cleaned_author = (author_id or "").strip() if author_id is not None else ""
    if cleaned_author and not is_discord_id(cleaned_author):
        raise ValueError("Unexpected Discord author ID")
    cleaned_min = (min_id or "").strip() if min_id is not None else ""
    if cleaned_min and not is_discord_id(cleaned_min):
        raise ValueError("Unexpected Discord min_id")
    if not cleaned and not cleaned_author:
        raise ValueError("Search content or author_id must not be empty")
    if not isinstance(offset, int) or offset < 0 or offset > 9975:
        raise ValueError("Search offset must be between 0 and 9975")
    query_params: dict[str, Any] = {"offset": offset}
    if cleaned:
        query_params["content"] = cleaned
    if cleaned_author:
        query_params["author_id"] = cleaned_author
    if cleaned_min:
        query_params["min_id"] = cleaned_min
    params = urlencode(query_params)
    url = f"{DISCORD_API}/guilds/{guild_id}/messages/search?{params}"
    for attempt in range(max(1, max_202_retries) + 1):
        status, headers, body = _http(
            Request(url, headers=_discord_headers(token)),
            attempts=2,
            timeout=timeout,
            max_retry_delay=15.0,
        )
        payload = json.loads(body) if body else {}
        if status == 202:
            if attempt >= max_202_retries:
                raise TransientAPIError("Discord guild search index is still building (HTTP 202)")
            retry_after = 2.0
            if isinstance(payload, dict) and isinstance(payload.get("retry_after"), (int, float)):
                retry_after = max(0.0, min(float(payload["retry_after"]), 15.0))
            elif headers is not None and headers.get("Retry-After") is not None:
                try:
                    retry_after = max(0.0, min(float(headers.get("Retry-After")), 15.0))
                except (TypeError, ValueError):
                    retry_after = 2.0
            sleep_fn(retry_after)
            continue
        if status != 200:
            raise RuntimeError(f"discord.com returned HTTP {status}")
        if not isinstance(payload, dict):
            raise RuntimeError("Discord returned an unexpected guild message search response")
        return payload
    raise TransientAPIError("Discord guild search index did not become ready")


def add_reaction(channel_id: str, message_id: str, emoji: str, token: str) -> None:
    """PUT one reaction on a message. Callers log and swallow Discord errors."""
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        raise ValueError("Unexpected Discord message id")
    if not isinstance(emoji, str) or not emoji or any(ch in emoji for ch in "/\\"):
        raise ValueError("Unexpected reaction")
    status, _headers, _body = _http(Request(
        f"{DISCORD_API}/channels/{channel_id}/messages/{message_id}/reactions/{quote(emoji, safe='')}/@me",
        data=b"",
        method="PUT",
        headers=_discord_headers(token),
    ))
    if status not in {200, 204}:
        raise RuntimeError(f"discord.com returned HTTP {status}")


def post_message(
    channel_id: str,
    token: str,
    message: dict[str, Any],
    *,
    mention_roles: list[str] | None = None,
) -> dict[str, Any]:
    mentions = message.get("allowed_mentions") or {}
    users = mentions.get("users", [])
    roles = list(mention_roles or [])
    if (
        not isinstance(users, list)
        or len(users) > 100
        or any(not is_discord_id(user_id) for user_id in users)
    ):
        raise ValueError("Only explicit Discord user IDs may be mentioned")
    # Roles stuffed into the message are ignored. Callers pass mention_roles.
    if len(roles) > 1 or any(not is_discord_id(role_id) for role_id in roles):
        raise ValueError("Only one explicit Discord role ID may be mentioned")
    allowed: dict[str, Any] = {"parse": [], "users": users}
    if roles:
        allowed["roles"] = roles
    message = {**message, "allowed_mentions": allowed}
    response = _request_json(Request(
        f"{DISCORD_API}/channels/{channel_id}/messages",
        data=json.dumps(message).encode("utf-8"),
        method="POST",
        headers={**_discord_headers(token), "Content-Type": "application/json"},
    ))
    if (
        not isinstance(response, dict)
        or not is_discord_id(response.get("id"))
        or response.get("channel_id") != channel_id
    ):
        raise RuntimeError("Discord did not return a valid message receipt")
    return response
