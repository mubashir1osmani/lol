"""Authentication helpers for the Aria dashboard.

Supports HTTP Basic auth and HMAC-signed session cookies validated against
``DASHBOARD_PASSWORD``. Pure stdlib so unit tests run offline with zero
third-party packages.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import time
from collections.abc import Mapping

SESSION_COOKIE_NAME = "aria_dashboard_session"
SESSION_TTL_SECONDS = 86400
_SIGNING_DOMAIN = b"aria-dashboard-session-v1:"


def configured_password(env: Mapping[str, str] | None = None) -> str:
    """Return the configured ``DASHBOARD_PASSWORD`` (empty string when unset)."""
    source = os.environ if env is None else env
    return (source.get("DASHBOARD_PASSWORD") or "").strip()


def is_password_configured(env: Mapping[str, str] | None = None) -> bool:
    """True only when ``DASHBOARD_PASSWORD`` is non-empty."""
    return bool(configured_password(env))


def verify_password(candidate: str | None, env: Mapping[str, str] | None = None) -> bool:
    """Constant-time password check against ``DASHBOARD_PASSWORD``."""
    expected = configured_password(env)
    if not expected or not isinstance(candidate, str) or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _signing_key(env: Mapping[str, str] | None = None) -> bytes:
    source = os.environ if env is None else env
    explicit = (source.get("DASHBOARD_SESSION_SECRET") or "").strip()
    base = explicit.encode("utf-8") if explicit else configured_password(source).encode("utf-8")
    return hashlib.sha256(_SIGNING_DOMAIN + base).digest()


def create_session_token(
    *,
    env: Mapping[str, str] | None = None,
    now: float | None = None,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> str:
    """Create a signed, expiring session cookie value."""
    if not is_password_configured(env):
        raise ValueError("DASHBOARD_PASSWORD must be configured to issue sessions")
    issued_at = int(time.time() if now is None else now)
    expires_at = issued_at + max(60, int(ttl_seconds))
    payload = f"v1.{expires_at}"
    sig = hmac.new(_signing_key(env), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_token(
    token: str | None,
    *,
    env: Mapping[str, str] | None = None,
    now: float | None = None,
) -> bool:
    """Validate signature and expiry of a session cookie value."""
    if not is_password_configured(env) or not isinstance(token, str) or not token:
        return False
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return False
    version, exp_str, provided_sig = parts
    if not exp_str.isdigit() or len(provided_sig) != 64:
        return False
    expires_at = int(exp_str)
    current = int(time.time() if now is None else now)
    if current > expires_at:
        return False
    payload = f"{version}.{exp_str}"
    expected_sig = hmac.new(_signing_key(env), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)


def verify_basic_auth_header(
    authorization: str | None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Validate an ``Authorization: Basic <base64>`` header against ``DASHBOARD_PASSWORD``."""
    if not is_password_configured(env) or not isinstance(authorization, str):
        return False
    scheme, _, encoded = authorization.strip().partition(" ")
    if scheme.lower() != "basic" or not encoded.strip():
        return False
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return False
    if ":" not in decoded:
        return False
    _username, password = decoded.split(":", 1)
    return verify_password(password, env=env)


def is_authenticated(
    *,
    authorization: str | None = None,
    session_cookie: str | None = None,
    env: Mapping[str, str] | None = None,
    now: float | None = None,
) -> bool:
    """Return True if either HTTP Basic auth or the signed session cookie is valid."""
    if not is_password_configured(env):
        return False
    if verify_basic_auth_header(authorization, env=env):
        return True
    return verify_session_token(session_cookie, env=env, now=now)


def configured_verify_ingest_secret(env: Mapping[str, str] | None = None) -> str:
    """Return the configured ``VERIFY_INGEST_SECRET`` (empty string when unset)."""
    source = os.environ if env is None else env
    return (source.get("VERIFY_INGEST_SECRET") or "").strip()


def is_verify_ingest_configured(env: Mapping[str, str] | None = None) -> bool:
    """True only when ``VERIFY_INGEST_SECRET`` is non-empty."""
    return bool(configured_verify_ingest_secret(env))


def verify_ingest_bearer_header(
    authorization: str | None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Validate an ``Authorization: Bearer <secret>`` header against ``VERIFY_INGEST_SECRET``."""
    expected = configured_verify_ingest_secret(env)
    if not expected or any(ch.isspace() for ch in expected) or not isinstance(authorization, str):
        return False
    scheme, sep, token = authorization.strip().partition(" ")
    if not sep or scheme.lower() != "bearer":
        return False
    provided = token.strip()
    if not provided or any(ch.isspace() for ch in provided):
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
