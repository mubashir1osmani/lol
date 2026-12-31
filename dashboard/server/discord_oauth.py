"""Discord OAuth2 (`identify email`) member verification flow for the public web service.

Pure stdlib only so offline unit tests run with zero third-party packages.
Raw OAuth access/refresh tokens are never logged or stored — the access token
is discarded immediately after fetching ``GET /api/v10/users/@me``.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from aria.core.config import is_discord_id
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

DISCORD_AUTHORIZE_URL = "https://discord.com/oauth2/authorize"
DISCORD_TOKEN_URL = "https://discord.com/api/v10/oauth2/token"
DISCORD_USERS_ME_URL = "https://discord.com/api/v10/users/@me"
DISCORD_API_BASE = "https://discord.com/api/v10"

STATE_COOKIE_NAME = "aria_discord_verify_state"
STATE_COOKIE_PATH = "/auth/discord"
STATE_TTL_SECONDS = 600
VERIFY_SESSION_COOKIE_NAME = "aria_discord_verify_sid"
VERIFY_SESSION_TTL_SECONDS = 86400
_VERIFY_SESSION_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")
MAX_DISCORD_RESPONSE_BYTES = 1_000_000
DEFAULT_DISCORD_TIMEOUT_SECONDS = 10.0

_SIGNING_DOMAIN = b"aria-discord-verify-state-v1:"
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{4,128}$")
_OAUTH_CODE_RE = re.compile(r"^[A-Za-z0-9._~+/=-]{4,256}$")
_USER_AGENT = "aria-discord-verify/1.0"


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise RuntimeError("Discord OAuth API redirects are disabled")


_DEFAULT_OPENER = build_opener(ProxyHandler({}), _NoRedirects()).open


class DiscordOAuthError(RuntimeError):
    """Raised when Discord OAuth token exchange or user lookup fails."""


@dataclass(frozen=True)
class DiscordVerifySettings:
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str
    guild_id: str
    verified_role_id: str
    state_secret: str = field(repr=False)
    bot_token: str = field(default="", repr=False)
    require_verified_email: bool = True
    invite_url: str = ""
    timeout_seconds: float = DEFAULT_DISCORD_TIMEOUT_SECONDS
    unverified_role_id: str | None = None


def _valid_redirect_uri(raw: str) -> str:
    url = (raw or "").strip()
    if not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
        return ""
    parts = urlsplit(url)
    is_https = parts.scheme == "https" and bool(parts.hostname)
    is_local_http = (
        parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"}
    )
    if (not is_https and not is_local_http) or parts.username or parts.password or parts.fragment:
        return ""
    if not parts.netloc:
        return ""
    return url


def _valid_https_url(raw: str) -> str:
    url = (raw or "").strip()
    if not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
        return ""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.fragment:
        return ""
    return url


def _parse_bool_flag(raw: str | None, *, default: bool) -> bool:
    if raw is None or not str(raw).strip():
        return default
    val = str(raw).strip().lower()
    if val in {"true", "1", "yes"}:
        return True
    if val in {"false", "0", "no"}:
        return False
    return default


def load_discord_verify_settings(
    env: Mapping[str, str] | None = None,
    *,
    has_worker: bool = False,
) -> DiscordVerifySettings | None:
    """Return validated Discord OAuth2 verification settings, or ``None`` if disabled/incomplete.

    Fails closed when required environment variables are unset or invalid so
    deploying without verification configured never breaks the dashboard.
    """
    source = os.environ if env is None else env
    client_id = (source.get("DISCORD_CLIENT_ID") or "").strip()
    client_secret = (source.get("DISCORD_CLIENT_SECRET") or "").strip()
    redirect_uri = _valid_redirect_uri(source.get("DISCORD_OAUTH_REDIRECT_URI") or "")
    guild_id = (source.get("DISCORD_GUILD_ID") or "").strip()
    role_id = (source.get("DISCORD_VERIFIED_ROLE_ID") or "").strip()
    bot_token = (source.get("DISCORD_BOT_TOKEN") or "").strip()

    state_secret = (
        (source.get("DISCORD_VERIFY_STATE_SECRET") or "").strip()
        or (source.get("DASHBOARD_SESSION_SECRET") or "").strip()
        or (source.get("DASHBOARD_PASSWORD") or "").strip()
        or (source.get("INTERNAL_API_TOKEN") or "").strip()
    )

    if (
        not _CLIENT_ID_RE.fullmatch(client_id)
        or not client_secret
        or any(ch.isspace() for ch in client_secret)
        or not redirect_uri
        or not is_discord_id(guild_id)
        or not is_discord_id(role_id)
        or not state_secret
    ):
        return None

    if not bot_token and not has_worker:
        return None

    require_verified_email = _parse_bool_flag(
        source.get("REQUIRE_VERIFIED_EMAIL"),
        default=True,
    )
    invite_url = _valid_https_url(source.get("DISCORD_INVITE_URL") or "")
    raw_unverified_role_id = (source.get("DISCORD_UNVERIFIED_ROLE_ID") or "").strip()
    unverified_role_id: str | None = None
    if raw_unverified_role_id:
        if not is_discord_id(raw_unverified_role_id) or raw_unverified_role_id == role_id:
            log.warning("Ignoring invalid DISCORD_UNVERIFIED_ROLE_ID value")
        else:
            unverified_role_id = raw_unverified_role_id

    return DiscordVerifySettings(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
        guild_id=guild_id,
        verified_role_id=role_id,
        state_secret=state_secret,
        bot_token=bot_token,
        require_verified_email=require_verified_email,
        invite_url=invite_url,
        unverified_role_id=unverified_role_id,
    )


def _state_signing_key(secret: str) -> bytes:
    return hashlib.sha256(_SIGNING_DOMAIN + secret.encode("utf-8")).digest()


def create_oauth_state(
    secret: str,
    *,
    now: float | None = None,
    ttl_seconds: int = STATE_TTL_SECONDS,
) -> str:
    """Create a cryptographically random, HMAC-signed, expiring OAuth CSRF state token."""
    if not secret:
        raise ValueError("State secret is required")
    issued_at = int(time.time() if now is None else now)
    expires_at = issued_at + max(60, int(ttl_seconds))
    nonce = secrets.token_hex(16)
    payload = f"v1.{expires_at}.{nonce}"
    sig = hmac.new(_state_signing_key(secret), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_oauth_state(
    state: str | None,
    cookie_state: str | None,
    secret: str,
    *,
    now: float | None = None,
    max_ttl_seconds: int = STATE_TTL_SECONDS,
) -> bool:
    """Validate OAuth CSRF state against both the HttpOnly cookie and the HMAC signature + expiry."""
    if (
        not secret
        or not isinstance(state, str)
        or not state
        or not isinstance(cookie_state, str)
        or not cookie_state
    ):
        return False
    if not hmac.compare_digest(state.encode("utf-8"), cookie_state.encode("utf-8")):
        return False
    parts = state.split(".")
    if len(parts) != 4 or parts[0] != "v1":
        return False
    version, exp_str, nonce, provided_sig = parts
    if not exp_str.isdigit() or len(nonce) != 32 or len(provided_sig) != 64:
        return False
    if not re.fullmatch(r"[0-9a-f]{32}", nonce) or not re.fullmatch(r"[0-9a-f]{64}", provided_sig):
        return False
    expires_at = int(exp_str)
    current = int(time.time() if now is None else now)
    if current > expires_at or expires_at > current + max(60, int(max_ttl_seconds)) + 60:
        return False
    payload = f"{version}.{exp_str}.{nonce}"
    expected_sig = hmac.new(
        _state_signing_key(secret),
        payload.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)


def build_discord_authorize_url(settings: DiscordVerifySettings, state: str) -> str:
    """Build the Discord OAuth2 authorize URL for ``identify email`` scopes."""
    query = urlencode({
        "client_id": settings.client_id,
        "redirect_uri": settings.redirect_uri,
        "response_type": "code",
        "scope": "identify email",
        "state": state,
        "prompt": "consent",
    })
    return f"{DISCORD_AUTHORIZE_URL}?{query}"


def is_valid_oauth_code(code: str | None) -> bool:
    return isinstance(code, str) and bool(_OAUTH_CODE_RE.fullmatch(code.strip()))


def _sanitize_discord_error(raw: object, *, secrets_to_scrub: tuple[str, ...] = ()) -> str:
    text = redact_secrets(str(raw or ""))
    for secret in secrets_to_scrub:
        if secret and len(secret) >= 4 and secret in text:
            text = text.replace(secret, "[redacted]")
    text = discord_safe(text)
    return " ".join(text.split())[:220]


class DiscordOAuthClient:
    """Minimal stdlib HTTP client for Discord OAuth2 verification and role assignment."""

    def __init__(
        self,
        *,
        opener: Callable[..., Any] | None = None,
        timeout_seconds: float = DEFAULT_DISCORD_TIMEOUT_SECONDS,
    ) -> None:
        self._opener = opener or _DEFAULT_OPENER
        self._timeout = max(1.0, float(timeout_seconds))

    def exchange_code(self, settings: DiscordVerifySettings, code: str) -> str:
        """Exchange an OAuth2 authorization code for an ephemeral access token.

        Only the access token is returned so the caller can fetch ``/users/@me``
        and immediately discard it. Any refresh token is ignored and never stored.
        """
        if not is_valid_oauth_code(code):
            raise DiscordOAuthError("Invalid OAuth authorization code.")
        form_body = urlencode({
            "client_id": settings.client_id,
            "client_secret": settings.client_secret,
            "grant_type": "authorization_code",
            "code": code.strip(),
            "redirect_uri": settings.redirect_uri,
        }).encode("utf-8")
        request = Request(
            DISCORD_TOKEN_URL,
            data=form_body,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
            },
        )
        scrub = (settings.client_secret, code.strip())
        try:
            response = self._opener(request, timeout=self._timeout)
            with response:
                status = getattr(response, "status", None) or response.getcode()
                raw = response.read(MAX_DISCORD_RESPONSE_BYTES + 1)
        except HTTPError as err:
            log.warning("Discord OAuth token exchange failed with HTTP %s", err.code)
            raise DiscordOAuthError(f"Discord token exchange failed (HTTP {err.code}).") from err
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            cleaned = _sanitize_discord_error(getattr(err, "reason", err), secrets_to_scrub=scrub)
            log.warning("Discord OAuth token exchange network error: %s", cleaned)
            raise DiscordOAuthError("Could not reach Discord to complete verification.") from err

        if len(raw) > MAX_DISCORD_RESPONSE_BYTES:
            raise DiscordOAuthError("Discord token response exceeded size limit.")
        if status != 200:
            raise DiscordOAuthError(f"Discord token exchange returned HTTP {status}.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as err:
            raise DiscordOAuthError("Discord returned an invalid token payload.") from err
        access_token = payload.get("access_token") if isinstance(payload, dict) else None
        if not isinstance(access_token, str) or not access_token.strip():
            raise DiscordOAuthError("Discord did not return an access token.")
        return access_token.strip()

    def fetch_user(self, access_token: str) -> dict[str, Any]:
        """Fetch ``GET /api/v10/users/@me`` using the short-lived OAuth access token."""
        if not isinstance(access_token, str) or not access_token.strip():
            raise DiscordOAuthError("Missing Discord access token.")
        token = access_token.strip()
        request = Request(
            DISCORD_USERS_ME_URL,
            method="GET",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
            },
        )
        try:
            response = self._opener(request, timeout=self._timeout)
            with response:
                status = getattr(response, "status", None) or response.getcode()
                raw = response.read(MAX_DISCORD_RESPONSE_BYTES + 1)
        except HTTPError as err:
            log.warning("Discord /users/@me lookup failed with HTTP %s", err.code)
            raise DiscordOAuthError(f"Discord user lookup failed (HTTP {err.code}).") from err
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            cleaned = _sanitize_discord_error(getattr(err, "reason", err), secrets_to_scrub=(token,))
            log.warning("Discord /users/@me lookup network error: %s", cleaned)
            raise DiscordOAuthError("Could not fetch your Discord profile.") from err

        if len(raw) > MAX_DISCORD_RESPONSE_BYTES:
            raise DiscordOAuthError("Discord profile response exceeded size limit.")
        if status != 200:
            raise DiscordOAuthError(f"Discord user lookup returned HTTP {status}.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as err:
            raise DiscordOAuthError("Discord returned an invalid profile payload.") from err
        if not isinstance(payload, dict):
            raise DiscordOAuthError("Discord returned an unexpected profile payload.")
        return {
            "id": str(payload.get("id") or "").strip(),
            "username": str(payload.get("username") or "").strip(),
            "global_name": str(payload.get("global_name") or "").strip(),
            "email": str(payload.get("email") or "").strip(),
            "verified": bool(payload.get("verified")),
        }

    def assign_role(
        self,
        guild_id: str,
        user_id: str,
        role_id: str,
        bot_token: str,
    ) -> dict[str, Any]:
        """Assign the configured Verified role via Discord's bot REST API."""
        if not (is_discord_id(guild_id) and is_discord_id(user_id) and is_discord_id(role_id)):
            raise ValueError("Invalid Discord guild, user, or role ID")
        token = (bot_token or "").strip()
        if not token:
            raise ValueError("DISCORD_BOT_TOKEN is required")
        url = f"{DISCORD_API_BASE}/guilds/{guild_id}/members/{user_id}/roles/{role_id}"
        request = Request(
            url,
            data=b"",
            method="PUT",
            headers={
                "Authorization": f"Bot {token}",
                "User-Agent": _USER_AGENT,
                "X-Audit-Log-Reason": "Aria member email verification",
            },
        )
        try:
            response = self._opener(request, timeout=self._timeout)
            with response:
                status = getattr(response, "status", None) or response.getcode()
                response.read(4096)
        except HTTPError as err:
            code = int(err.code)
            if code == 404:
                log.info(
                    "Discord role assignment returned 404 (user %s not in guild %s yet)",
                    user_id,
                    guild_id,
                )
                return {
                    "status": "not_in_guild",
                    "http_status": 404,
                    "detail": "Member is not in the Discord server yet.",
                }
            log.warning(
                "Discord role assignment failed for user %s in guild %s (HTTP %s)",
                user_id,
                guild_id,
                code,
            )
            return {
                "status": "error",
                "http_status": code,
                "detail": f"Discord returned HTTP {code}.",
            }
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            cleaned = _sanitize_discord_error(getattr(err, "reason", err), secrets_to_scrub=(token,))
            log.warning(
                "Discord role assignment network error for user %s in guild %s: %s",
                user_id,
                guild_id,
                cleaned,
            )
            return {
                "status": "error",
                "http_status": 502,
                "detail": cleaned or "Could not reach Discord.",
            }

        if status in {200, 204}:
            return {"status": "assigned", "http_status": int(status), "detail": ""}
        log.warning(
            "Discord role assignment returned unexpected HTTP %s for user %s in guild %s",
            status,
            user_id,
            guild_id,
        )
        return {
            "status": "error",
            "http_status": int(status),
            "detail": f"Discord returned HTTP {status}.",
        }

    def remove_role(
        self,
        guild_id: str,
        user_id: str,
        role_id: str,
        bot_token: str,
    ) -> dict[str, Any]:
        """Remove a role (e.g., Unverified) via Discord's bot REST API.

        Treats 200/204 and 404 (role/member absent) as non-fatal; logs 403 or
        other errors without raising so verification never fails on cleanup.
        """
        if not (is_discord_id(guild_id) and is_discord_id(user_id) and is_discord_id(role_id)):
            raise ValueError("Invalid Discord guild, user, or role ID")
        token = (bot_token or "").strip()
        if not token:
            raise ValueError("DISCORD_BOT_TOKEN is required")
        url = f"{DISCORD_API_BASE}/guilds/{guild_id}/members/{user_id}/roles/{role_id}"
        request = Request(
            url,
            method="DELETE",
            headers={
                "Authorization": f"Bot {token}",
                "User-Agent": _USER_AGENT,
                "X-Audit-Log-Reason": "Aria member email verification",
            },
        )
        try:
            response = self._opener(request, timeout=self._timeout)
            with response:
                status = getattr(response, "status", None) or response.getcode()
                response.read(4096)
        except HTTPError as err:
            code = int(err.code)
            if code == 404:
                log.info(
                    "Discord role removal returned 404 (role %s or user %s not present in guild %s)",
                    role_id,
                    user_id,
                    guild_id,
                )
                return {"status": "not_present", "http_status": 404, "detail": ""}
            log.warning(
                "Discord role removal failed for role %s on user %s in guild %s (HTTP %s)",
                role_id,
                user_id,
                guild_id,
                code,
            )
            return {
                "status": "error",
                "http_status": code,
                "detail": f"Discord returned HTTP {code}.",
            }
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            cleaned = _sanitize_discord_error(getattr(err, "reason", err), secrets_to_scrub=(token,))
            log.warning(
                "Discord role removal network error for role %s on user %s in guild %s: %s",
                role_id,
                user_id,
                guild_id,
                cleaned,
            )
            return {
                "status": "error",
                "http_status": 502,
                "detail": cleaned or "Could not reach Discord.",
            }

        if status in {200, 204}:
            return {"status": "removed", "http_status": int(status), "detail": ""}
        log.warning(
            "Discord role removal returned unexpected HTTP %s for role %s on user %s in guild %s",
            status,
            role_id,
            user_id,
            guild_id,
        )
        return {
            "status": "error",
            "http_status": int(status),
            "detail": f"Discord returned HTTP {status}.",
        }


def validate_discord_user_for_verification(
    user: Mapping[str, Any],
    *,
    require_verified_email: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate Discord ``/users/@me`` fields and return ``(cleaned_user, error_reason)``."""
    uid = str(user.get("id") or "").strip()
    if not is_discord_id(uid):
        return None, "missing_user_id"
    email = "".join(ch for ch in str(user.get("email") or "") if ord(ch) >= 32).strip()
    local, sep, domain = email.partition("@")
    if not email or len(email) > 320 or any(ch.isspace() for ch in email) or not sep or not local or not domain or "." not in domain:
        return None, "missing_email"
    email_verified = bool(user.get("verified"))
    if require_verified_email and not email_verified:
        return None, "unverified_email"
    username = discord_safe(redact_secrets("".join(ch for ch in str(user.get("username") or "") if ord(ch) >= 32).strip()))[:120]
    global_name = discord_safe(redact_secrets("".join(ch for ch in str(user.get("global_name") or "") if ord(ch) >= 32).strip()))[:120]
    return {
        "discord_user_id": uid,
        "discord_username": username,
        "discord_global_name": global_name,
        "email": email,
        "email_verified": email_verified,
    }, None


def render_verify_html_page(
    *,
    title: str,
    heading: str,
    message: str,
    status_kind: str = "info",
    action_href: str | None = None,
    action_label: str | None = None,
    secondary_href: str | None = None,
    secondary_label: str | None = None,
    detail_note: str | None = None,
) -> str:
    """Render a clean, warm, self-contained HTML confirmation/error page."""
    palette = {
        "success": ("#ecfdf5", "#047857", "#a7f3d0", "Verified"),
        "warning": ("#fffbeb", "#b45309", "#fde68a", "Action Needed"),
        "error": ("#fef2f2", "#b91c1c", "#fecaca", "Verification Issue"),
        "info": ("#eff6ff", "#1d4ed8", "#bfdbfe", "Member Verification"),
    }
    badge_bg, badge_fg, badge_border, badge_label = palette.get(status_kind, palette["info"])

    safe_title = html.escape(title)
    safe_heading = html.escape(heading)
    safe_message = html.escape(message)

    detail_html = ""
    if detail_note:
        detail_html = f"<p class='note'>{html.escape(detail_note)}</p>"

    actions: list[str] = []
    if action_href and action_label:
        actions.append(
            f"<a class='btn btn-primary' href='{html.escape(action_href, quote=True)}'>"
            f"{html.escape(action_label)}</a>"
        )
    if secondary_href and secondary_label:
        actions.append(
            f"<a class='btn btn-secondary' href='{html.escape(secondary_href, quote=True)}'>"
            f"{html.escape(secondary_label)}</a>"
        )
    actions_html = f"<div class='actions'>{''.join(actions)}</div>" if actions else ""

    return (
        "<!doctype html>"
        "<html lang='en'>"
        "<head>"
        "<meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{safe_title} · LiteLLM Discord</title>"
        "<style>"
        "body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;"
        "padding:24px;background:linear-gradient(180deg,#f7fbff 0%,#eef5ff 100%);"
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#0f172a;}"
        ".card{width:100%;max-width:480px;background:#ffffff;border:1px solid #dbeafe;"
        "border-radius:16px;padding:32px;box-shadow:0 12px 32px rgba(15,23,42,0.08);}"
        f".badge{{display:inline-block;padding:5px 12px;border-radius:999px;font-size:12px;"
        f"font-weight:600;letter-spacing:0.02em;background:{badge_bg};color:{badge_fg};"
        f"border:1px solid {badge_border};margin-bottom:16px;}}"
        "h1{margin:0 0 12px;font-size:24px;line-height:1.25;color:#0b2545;}"
        "p{margin:0 0 16px;font-size:15px;line-height:1.6;color:#334155;}"
        ".note{font-size:13px;color:#64748b;background:#f8fafc;border:1px solid #e2e8f0;"
        "border-radius:10px;padding:12px 14px;}"
        ".actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:20px;}"
        ".btn{display:inline-block;padding:10px 18px;border-radius:10px;font-size:14px;"
        "font-weight:600;text-decoration:none;transition:opacity 0.15s ease;}"
        ".btn:hover{opacity:0.9;}"
        ".btn-primary{background:#2563eb;color:#ffffff;}"
        ".btn-secondary{background:#f1f5f9;color:#1e293b;border:1px solid #cbd5e1;}"
        ".footer{margin-top:22px;padding-top:14px;border-top:1px solid #f1f5f9;"
        "font-size:12px;color:#94a3b8;}"
        "</style>"
        "</head>"
        "<body>"
        "<main class='card'>"
        f"<div class='badge'>{html.escape(badge_label)}</div>"
        f"<h1>{safe_heading}</h1>"
        f"<p>{safe_message}</p>"
        f"{detail_html}"
        f"{actions_html}"
        "<div class='footer'>LiteLLM Community · Aria Member Verification</div>"
        "</main>"
        "</body>"
        "</html>"
    )


_AUTOMATED_UA_MARKERS: tuple[str, ...] = (
    "discordbot",
    "slackbot",
    "slack-imgproxy",
    "grokbot",
    "twitterbot",
    "facebookexternalhit",
    "facebot",
    "linkedinbot",
    "whatsapp",
    "telegrambot",
    "applebot",
    "googlebot",
    "bingbot",
    "yandexbot",
    "duckduckbot",
    "baiduspider",
    "embedly",
    "quora link preview",
    "outbrain",
    "pinterest",
    "vkshare",
    "w3c_validator",
    "curl/",
    "wget/",
    "go-http-client",
    "python-requests",
    "python-urllib",
    "python-httpx",
    "aiohttp",
    "okhttp",
    "java/",
    "node-fetch",
    "undici",
    "axios/",
    "libwww-perl",
    "postmanruntime",
    "insomnia/",
    "uptimerobot",
    "render/",
    "kube-probe",
    "healthcheck",
    "pingdom",
    "datadog",
    "better stack",
    "checkly",
    "statuscake",
    "newrelicpinger",
    "cloudflare-healthchecks",
    "headlesschrome",
    "phantomjs",
    "playwright",
    "puppeteer",
    "selenium",
    "crawler",
    "spider",
    "slurp",
    "scraper",
)
_AUTOMATED_UA_REGEX = re.compile(
    r"(?:^|[^a-z0-9])(?:curl|wget|bot|preview|probe|monitor|fetcher)(?:$|[^a-z0-9])"
)
_PREFETCH_PURPOSES = frozenset({"prefetch", "preview", "prerender"})
_OAUTH_ERROR_CLEAN = re.compile(r"[^a-z0-9_.-]+")


def is_automated_verify_request(
    user_agent: str | None,
    *,
    method: str = "GET",
    purpose: str | None = None,
) -> bool:
    """Return True for link-previewers, bots, health-checkers, prefetches, and CLI tools."""
    if str(method or "GET").strip().upper() == "HEAD":
        return True
    if purpose:
        cleaned_purpose = str(purpose).strip().lower()
        if any(token in cleaned_purpose for token in _PREFETCH_PURPOSES):
            return True
    ua = str(user_agent or "").strip().lower()
    if not ua:
        return True
    if any(marker in ua for marker in _AUTOMATED_UA_MARKERS):
        return True
    return bool(_AUTOMATED_UA_REGEX.search(ua))


def sanitize_oauth_error_code(raw: str | None, *, fallback: str = "oauth_error") -> str:
    """Return a short safe slug for an OAuth error parameter (never tokens/codes/PII)."""
    text = redact_secrets(str(raw or "")).strip().lower()
    if not text:
        return fallback
    slug = _OAUTH_ERROR_CLEAN.sub("_", text).strip("_.-")[:64]
    return slug or fallback


def validate_verify_session_id(raw: str | None) -> str:
    """Return a validated opaque hex verification session ID, or '' if invalid."""
    text = str(raw or "").strip().lower()
    if _VERIFY_SESSION_ID_RE.fullmatch(text):
        return text
    return ""


def get_or_create_verify_session_id(existing: str | None) -> str:
    """Reuse an existing valid opaque session ID cookie or mint a new random hex ID."""
    cleaned = validate_verify_session_id(existing)
    if cleaned:
        return cleaned
    return secrets.token_hex(16)
