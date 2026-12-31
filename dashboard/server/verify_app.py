"""Standalone FastAPI web service for public Discord OAuth2 member verification.

Isolates the public unauthenticated Discord OAuth2 verification endpoints from
the admin dashboard (``dashboard/server/app.py``) so the admin dashboard URL is
never exposed to Discord members.

Runnable via:
    uvicorn dashboard.server.verify_app:app --host 0.0.0.0 --port $PORT

Mounts ONLY:
    - ``GET /auth/discord/verify``
    - ``GET /auth/discord/callback``
    - ``GET /healthz``
"""

import asyncio
import logging
import os
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aria.pr_review.reviews import redact_secrets
from dashboard.server.discord_oauth import (
    STATE_COOKIE_NAME,
    STATE_COOKIE_PATH,
    STATE_TTL_SECONDS,
    VERIFY_SESSION_COOKIE_NAME,
    VERIFY_SESSION_TTL_SECONDS,
    DiscordOAuthClient,
    DiscordOAuthError,
    build_discord_authorize_url,
    create_oauth_state,
    get_or_create_verify_session_id,
    is_automated_verify_request,
    is_valid_oauth_code,
    load_discord_verify_settings,
    render_verify_html_page,
    sanitize_oauth_error_code,
    validate_discord_user_for_verification,
    validate_verify_session_id,
    verify_oauth_state,
)
from dashboard.server.worker_client import (
    WorkerApiClient,
    WorkerApiConfigError,
    WorkerApiError,
    WorkerRestartingError,
    load_worker_api_settings,
)

log = logging.getLogger(__name__)


def _is_https_request(request: Any) -> bool:
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if forwarded == "https":
        return True
    return str(getattr(request.url, "scheme", "")).lower() == "https"


def _add_security_headers(response: Any) -> Any:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers["Cache-Control"] = "no-store"
    return response


def _resolve_db_path(env: Mapping[str, str]) -> str | None:
    explicit = (env.get("DASHBOARD_DB_PATH") or env.get("ROLES_DB_PATH") or "").strip()
    if explicit:
        return explicit
    default = Path.cwd() / ".data" / "contributor_roles.db"
    if default.is_file():
        return str(default)
    return None


def create_verify_app(
    *,
    env: Mapping[str, str] | None = None,
    store_factory: Callable[[], Any] | None = None,
    worker_client_factory: Callable[[], WorkerApiClient | None] | None = None,
    discord_oauth_client_factory: Callable[[], DiscordOAuthClient] | None = None,
    clock: Callable[[], Any] | None = None,
) -> Any:
    """Build and configure the standalone FastAPI Discord verification application."""
    from fastapi import BackgroundTasks, FastAPI, Query, Request
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

    def _current_env() -> Mapping[str, str]:
        return os.environ if env is None else env

    def _now() -> Any:
        if clock is not None:
            return clock()
        return datetime.now(timezone.utc)

    def _now_epoch_and_iso() -> tuple[float, str]:
        when = _now()
        ts = when.timestamp() if hasattr(when, "timestamp") else float(when)
        iso_str = when.isoformat() if hasattr(when, "isoformat") else str(when)
        return ts, iso_str

    store_cache: dict[str, Any] = {}

    def _open_store_for_write() -> Any:
        if store_factory is not None:
            return store_factory()
        path = _resolve_db_path(_current_env())
        if not path:
            return None
        cached = store_cache.get(path)
        if cached is not None:
            return cached
        from aria.core.store import Store

        opened = Store(path)
        store_cache[path] = opened
        return opened

    def _resolve_worker_client() -> tuple[WorkerApiClient | None, str | None]:
        if worker_client_factory is not None:
            try:
                return worker_client_factory(), None
            except WorkerApiConfigError as err:
                return None, str(err)
        try:
            settings = load_worker_api_settings(_current_env())
        except WorkerApiConfigError as err:
            return None, str(err)
        if settings is None:
            return None, None
        return WorkerApiClient(settings), None

    def _get_discord_oauth_client() -> DiscordOAuthClient:
        if discord_oauth_client_factory is not None:
            return discord_oauth_client_factory()
        return DiscordOAuthClient()

    def _resolve_verify_settings() -> tuple[Any, WorkerApiClient | None, str | None]:
        worker, worker_config_error = _resolve_worker_client()
        settings = load_discord_verify_settings(
            _current_env(),
            has_worker=worker is not None and worker_config_error is None,
        )
        return settings, worker, worker_config_error

    def _verify_html(
        status_code: int,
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
        clear_state_cookie: bool = False,
    ) -> HTMLResponse:
        page = render_verify_html_page(
            title=title,
            heading=heading,
            message=message,
            status_kind=status_kind,
            action_href=action_href,
            action_label=action_label,
            secondary_href=secondary_href,
            secondary_label=secondary_label,
            detail_note=detail_note,
        )
        response = HTMLResponse(page, status_code=status_code)
        if clear_state_cookie:
            response.delete_cookie(key=STATE_COOKIE_NAME, path=STATE_COOKIE_PATH)
        return _add_security_headers(response)

    def _complete_discord_verification(
        settings: Any,
        worker: WorkerApiClient | None,
        code: str,
        now_iso: str,
        *,
        session_id: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Exchange OAuth code, fetch user, persist verified member, and assign Discord role."""
        client = _get_discord_oauth_client()
        access_token = client.exchange_code(settings, code)
        try:
            raw_user = client.fetch_user(access_token)
        finally:
            access_token = ""

        cleaned_user, validation_err = validate_discord_user_for_verification(
            raw_user,
            require_verified_email=settings.require_verified_email,
        )
        if validation_err is not None or cleaned_user is None:
            raw_uid = str((raw_user or {}).get("id") or "").strip()
            return validation_err or "invalid_user", {"discord_user_id": raw_uid}

        record: dict[str, Any] = {
            **cleaned_user,
            "guild_id": settings.guild_id,
            "verified_at": now_iso,
            "updated_at": now_iso,
        }

        def _best_effort_remove_unverified(user_id: str) -> None:
            unverified_role_id = getattr(settings, "unverified_role_id", None)
            if not unverified_role_id or unverified_role_id == settings.verified_role_id:
                return
            try:
                client.remove_role(
                    settings.guild_id,
                    user_id,
                    unverified_role_id,
                    settings.bot_token,
                )
            except Exception as err:
                log.warning(
                    "Best-effort removal of Unverified role %s failed for user %s: %s",
                    unverified_role_id,
                    user_id,
                    redact_secrets(str(err)),
                )

        if worker is not None and not settings.bot_token:
            res = worker.upsert_verified_member(
                record,
                assign_role=True,
                role_id=settings.verified_role_id,
                unverified_role_id=getattr(settings, "unverified_role_id", None),
                session_id=session_id or None,
            )
            role_res = res.get("role_assignment") or {"status": "error", "http_status": 502}
            return "completed", {"member": res.get("member") or record, "role": role_res}

        if worker is not None:
            worker.upsert_verified_member(
                record,
                assign_role=False,
                session_id=session_id or None,
            )
            role_res = client.assign_role(
                settings.guild_id,
                cleaned_user["discord_user_id"],
                settings.verified_role_id,
                settings.bot_token,
            )
            if role_res.get("status") == "assigned":
                _best_effort_remove_unverified(cleaned_user["discord_user_id"])
                try:
                    worker.upsert_verified_member(
                        {**record, "role_assigned_at": now_iso},
                        assign_role=False,
                    )
                except WorkerApiError as err:
                    log.warning("Could not update role_assigned_at via worker API: %s", err)
            return "completed", {"member": record, "role": role_res}

        store = _open_store_for_write()
        if store is None:
            return "storage_unavailable", {}

        store.upsert_verified_member(
            cleaned_user["discord_user_id"],
            discord_username=cleaned_user["discord_username"],
            discord_global_name=cleaned_user["discord_global_name"],
            email=cleaned_user["email"],
            email_verified=cleaned_user["email_verified"],
            guild_id=settings.guild_id,
            verified_at=now_iso,
            updated_at=now_iso,
            session_id=session_id or None,
        )
        role_res = client.assign_role(
            settings.guild_id,
            cleaned_user["discord_user_id"],
            settings.verified_role_id,
            settings.bot_token,
        )
        if role_res.get("status") == "assigned":
            _best_effort_remove_unverified(cleaned_user["discord_user_id"])
            store.mark_verified_member_role_assigned(
                cleaned_user["discord_user_id"],
                now_iso,
            )
        return "completed", {"member": record, "role": role_res}

    _funnel_event_timeout_seconds = 1.5

    def _is_human_verify_request(request: Request) -> bool:
        purpose = (
            request.headers.get("sec-purpose")
            or request.headers.get("purpose")
            or request.headers.get("x-purpose")
        )
        return not is_automated_verify_request(
            request.headers.get("user-agent"),
            method=request.method,
            purpose=purpose,
        )

    def _record_funnel_event_best_effort(
        worker: WorkerApiClient | None,
        guild_id: str,
        event_type: str,
        *,
        detail: str = "",
        created_at: str = "",
        session_id: str = "",
        discord_user_id: str = "",
    ) -> None:
        try:
            if worker is not None:
                worker.record_verification_event(
                    event_type,
                    guild_id=guild_id,
                    detail=detail,
                    created_at=created_at,
                    session_id=session_id,
                    discord_user_id=discord_user_id,
                    timeout_seconds=_funnel_event_timeout_seconds,
                )
                return
            store = _open_store_for_write()
            if store is not None:
                store.record_verification_funnel_event(
                    event_type,
                    guild_id=guild_id,
                    detail=detail,
                    created_at=created_at,
                    session_id=session_id,
                    discord_user_id=discord_user_id,
                )
        except Exception as err:
            log.debug(
                "Best-effort verification funnel event (%s) failed: %s",
                event_type,
                redact_secrets(str(err)),
            )

    app = FastAPI(
        title="Aria Discord Member Verification",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/healthz")
    async def healthz() -> Any:
        return _add_security_headers(JSONResponse({"status": "ok"}))

    @app.get("/auth/discord/verify")
    async def discord_verify_start(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> Any:
        settings, worker, _worker_err = _resolve_verify_settings()
        if settings is None:
            return _verify_html(
                503,
                title="Verification Unavailable",
                heading="Verification is not enabled yet",
                message=(
                    "Member verification is currently disabled on this server. "
                    "Please check back soon or reach out to a moderator in Discord."
                ),
                status_kind="info",
            )
        now_epoch, now_iso = _now_epoch_and_iso()
        state = create_oauth_state(
            settings.state_secret,
            now=now_epoch,
            ttl_seconds=STATE_TTL_SECONDS,
        )
        authorize_url = build_discord_authorize_url(settings, state)
        session_id = get_or_create_verify_session_id(request.cookies.get(VERIFY_SESSION_COOKIE_NAME))
        if _is_human_verify_request(request):
            background_tasks.add_task(
                _record_funnel_event_best_effort,
                worker,
                settings.guild_id,
                "verify_started",
                created_at=now_iso,
                session_id=session_id,
            )
        is_https = _is_https_request(request)
        response = RedirectResponse(url=authorize_url, status_code=302)
        response.set_cookie(
            key=STATE_COOKIE_NAME,
            value=state,
            max_age=STATE_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path=STATE_COOKIE_PATH,
        )
        response.set_cookie(
            key=VERIFY_SESSION_COOKIE_NAME,
            value=session_id,
            max_age=VERIFY_SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path=STATE_COOKIE_PATH,
        )
        return _add_security_headers(response)

    @app.get("/auth/discord/callback")
    async def discord_verify_callback(
        request: Request,
        background_tasks: BackgroundTasks,
        code: str | None = Query(default=None),
        state: str | None = Query(default=None),
        error: str | None = Query(default=None),
    ) -> Any:
        settings, worker, _worker_err = _resolve_verify_settings()
        if settings is None:
            return _verify_html(
                503,
                title="Verification Unavailable",
                heading="Verification is not enabled yet",
                message=(
                    "Member verification is currently disabled on this server. "
                    "Please check back soon or reach out to a moderator in Discord."
                ),
                status_kind="info",
                clear_state_cookie=True,
            )

        now_epoch, now_iso = _now_epoch_and_iso()
        session_id = validate_verify_session_id(request.cookies.get(VERIFY_SESSION_COOKIE_NAME))

        if error:
            cleaned_error = error.strip().lower()
            if cleaned_error == "access_denied":
                if _is_human_verify_request(request):
                    background_tasks.add_task(
                        _record_funnel_event_best_effort,
                        worker,
                        settings.guild_id,
                        "verify_denied",
                        detail="access_denied",
                        created_at=now_iso,
                        session_id=session_id,
                    )
                return _verify_html(
                    400,
                    title="Verification Cancelled",
                    heading="Verification was cancelled",
                    message=(
                        "You cancelled the Discord authorization prompt, so nothing was saved. "
                        "Click below whenever you're ready to try again and unlock the server."
                    ),
                    status_kind="warning",
                    action_href="/auth/discord/verify",
                    action_label="Try again",
                    clear_state_cookie=True,
                )
            if _is_human_verify_request(request):
                background_tasks.add_task(
                    _record_funnel_event_best_effort,
                    worker,
                    settings.guild_id,
                    "verify_error",
                    detail=sanitize_oauth_error_code(error),
                    created_at=now_iso,
                    session_id=session_id,
                )
            return _verify_html(
                400,
                title="Verification Failed",
                heading="Discord didn't complete authorization",
                message="Discord returned an authorization error. Please try verifying again.",
                status_kind="error",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )

        cookie_state = request.cookies.get(STATE_COOKIE_NAME)
        if not verify_oauth_state(
            state,
            cookie_state,
            settings.state_secret,
            now=now_epoch,
            max_ttl_seconds=STATE_TTL_SECONDS,
        ):
            return _verify_html(
                400,
                title="Session Expired",
                heading="Verification link expired or invalid",
                message=(
                    "For your security, verification sessions expire after 10 minutes and "
                    "must finish in the same browser where you started. Click below to start fresh."
                ),
                status_kind="error",
                action_href="/auth/discord/verify",
                action_label="Start verification again",
                clear_state_cookie=True,
            )

        if not is_valid_oauth_code(code):
            return _verify_html(
                400,
                title="Missing Code",
                heading="Missing Discord confirmation code",
                message="That callback link is missing its Discord authorization code. Please try again.",
                status_kind="error",
                action_href="/auth/discord/verify",
                action_label="Start verification again",
                clear_state_cookie=True,
            )

        try:
            outcome, detail = await asyncio.to_thread(
                _complete_discord_verification,
                settings,
                worker,
                code.strip(),
                now_iso,
                session_id=session_id,
            )
        except DiscordOAuthError:
            if _is_human_verify_request(request):
                background_tasks.add_task(
                    _record_funnel_event_best_effort,
                    worker,
                    settings.guild_id,
                    "verify_error",
                    detail="oauth_exchange_failed",
                    created_at=now_iso,
                    session_id=session_id,
                )
            return _verify_html(
                502,
                title="Discord Error",
                heading="Couldn't verify with Discord",
                message=(
                    "We couldn't confirm your login with Discord right now. "
                    "Please click below to try again."
                ),
                status_kind="error",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )
        except (WorkerRestartingError, WorkerApiError) as err:
            log.warning("Discord verification persistence failed via worker API: %s", err)
            return _verify_html(
                503,
                title="Temporarily Unavailable",
                heading="Aria is updating — please try again",
                message=(
                    "Aria's backend is briefly restarting, so we couldn't save your verification yet. "
                    "Wait a few seconds and click Try again."
                ),
                status_kind="warning",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )

        if outcome == "missing_email":
            if _is_human_verify_request(request):
                background_tasks.add_task(
                    _record_funnel_event_best_effort,
                    worker,
                    settings.guild_id,
                    "verify_error",
                    detail="missing_email",
                    created_at=now_iso,
                    session_id=session_id,
                    discord_user_id=str(detail.get("discord_user_id") or "").strip(),
                )
            return _verify_html(
                400,
                title="Email Required",
                heading="No email address found on your Discord account",
                message=(
                    "Discord didn't share an email address for your account. "
                    "Please add and verify an email address in Discord (User Settings -> My Account), "
                    "then try again."
                ),
                status_kind="warning",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )
        if outcome == "unverified_email":
            if _is_human_verify_request(request):
                background_tasks.add_task(
                    _record_funnel_event_best_effort,
                    worker,
                    settings.guild_id,
                    "verify_error",
                    detail="unverified_email",
                    created_at=now_iso,
                    session_id=session_id,
                    discord_user_id=str(detail.get("discord_user_id") or "").strip(),
                )
            return _verify_html(
                400,
                title="Verify Your Email",
                heading="Please verify your Discord email first",
                message=(
                    "Your Discord account has an email address, but it hasn't been verified with Discord yet. "
                    "Check your inbox for Discord's verification email (or resend it in User Settings -> My Account), "
                    "then click Try again."
                ),
                status_kind="warning",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )
        if outcome == "storage_unavailable":
            return _verify_html(
                503,
                title="Temporarily Unavailable",
                heading="Verification storage is not available right now",
                message="Please try again in a moment or let a server moderator know.",
                status_kind="error",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )
        if outcome != "completed":
            return _verify_html(
                400,
                title="Verification Failed",
                heading="Couldn't verify your Discord account",
                message="Discord returned an incomplete user profile. Please try again.",
                status_kind="error",
                action_href="/auth/discord/verify",
                action_label="Try again",
                clear_state_cookie=True,
            )

        member = detail.get("member") or {}
        role_res = detail.get("role") or {}
        display_handle = member.get("discord_global_name") or member.get("discord_username") or "member"
        role_status = role_res.get("status")

        if role_status == "assigned":
            return _verify_html(
                200,
                title="You're Verified",
                heading="You're verified!",
                message="Head back to Discord — the channels are now unlocked.",
                status_kind="success",
                detail_note=f"Signed in as {display_handle}. Your Verified role has been granted.",
                clear_state_cookie=True,
            )

        if role_status == "not_in_guild":
            return _verify_html(
                200,
                title="Join the Server First",
                heading="Almost there — join the Discord server first",
                message=(
                    "We saved your verification, but it looks like you haven't joined the LiteLLM "
                    "Discord server yet. Make sure you've joined the server, then click Verify again "
                    "to unlock all channels."
                ),
                status_kind="warning",
                action_href="/auth/discord/verify",
                action_label="Verify again",
                secondary_href=settings.invite_url or None,
                secondary_label="Join Discord server" if settings.invite_url else None,
                detail_note=f"Verification saved for {display_handle}.",
                clear_state_cookie=True,
            )

        return _verify_html(
            502,
            title="Role Assignment Issue",
            heading="Verification saved, but we couldn't assign your role yet",
            message=(
                "We saved your verification details, but Discord didn't let Aria grant the "
                "Verified role right now. Please click Try again in a moment, or ping a moderator in #verify."
            ),
            status_kind="warning",
            action_href="/auth/discord/verify",
            action_label="Try again",
            detail_note=f"Verification saved for {display_handle}.",
            clear_state_cookie=True,
        )

    return app


try:
    app = create_verify_app()
except ImportError:
    app = None
