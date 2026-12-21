"""FastAPI web service for the Aria PR Review Dashboard.

Serves the compiled Elm frontend and exposes authenticated JSON endpoints that
proxy LiteLLM Lens server-side so ``LENS_ADMIN_TOKEN`` never reaches the browser.
Refuses to serve if ``DASHBOARD_PASSWORD`` is unset.
"""

import asyncio
import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from dashboard.server.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    is_authenticated,
    is_password_configured,
    verify_password,
)
from dashboard.server.lens_client import (
    LensClient,
    LensConfigError,
    LensQueryError,
    TraceCostCache,
    load_lens_settings,
    resolve_date_range,
)
from dashboard.server.contributors import (
    load_contributor_prs_from_store,
    load_contributor_prs_from_worker,
    load_contributors_from_store,
    load_contributors_from_worker,
    load_monthly_card_data_from_store,
    load_monthly_card_data_from_worker,
    parse_contributor_card_query,
    parse_contributor_prs_query,
    parse_contributors_query,
    unavailable_contributors,
)
from dashboard.server.insights import (
    guild_id_from_env,
    load_insights_from_store,
    load_insights_from_worker,
    members_intent_from_env,
    parse_insights_days,
    unavailable_insights,
)
from dashboard.server.todo import (
    CachingGitHubLookup,
    build_discord_todo,
    caching_github_lookup,
    github_token_from_env,
    load_discord_todo,
    load_discord_todo_from_worker,
    parse_pr_input,
    public_notes,
    repository_from_env,
    resolve_db_path,
    unavailable_todo,
)
from dashboard.server.discord_oauth import (
    STATE_COOKIE_NAME,
    STATE_COOKIE_PATH,
    STATE_TTL_SECONDS,
    DiscordOAuthClient,
    DiscordOAuthError,
    build_discord_authorize_url,
    create_oauth_state,
    is_valid_oauth_code,
    load_discord_verify_settings,
    render_verify_html_page,
    validate_discord_user_for_verification,
    verify_oauth_state,
)
from dashboard.server.verified_members import (
    MAX_VERIFIED_LIMIT,
    load_verified_members_from_store,
    load_verified_members_from_worker,
    parse_verified_members_query,
    render_verified_members_csv,
    unavailable_verified_members,
)
from dashboard.server.worker_client import (
    WorkerApiClient,
    WorkerApiConfigError,
    WorkerApiError,
    WorkerRestartingError,
    load_worker_api_settings,
)

log = logging.getLogger(__name__)

DEFAULT_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
_DISABLED_MESSAGE = "Dashboard disabled: DASHBOARD_PASSWORD is not configured."


def _is_https_request(request: Any) -> bool:
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if forwarded == "https":
        return True
    return str(getattr(request.url, "scheme", "")).lower() == "https"


def _add_security_headers(response: Any, *, is_api: bool) -> Any:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if is_api:
        response.headers["Cache-Control"] = "no-store"
    else:
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


def create_app(
    *,
    env: Mapping[str, str] | None = None,
    lens_client_factory: Callable[[], LensClient] | None = None,
    frontend_dir: Path | None = None,
    store_factory: Callable[[], Any] | None = None,
    worker_client_factory: Callable[[], WorkerApiClient | None] | None = None,
    github_pr_lookup: Callable[[str, int], Mapping[str, Any] | None] | None = None,
    clock: Callable[[], Any] | None = None,
    card_avatar_fetcher: Callable[[str], bytes | None] | None = None,
    card_background_fetcher: Callable[[str, tuple[int, int]], bytes | None] | None = None,
    discord_oauth_client_factory: Callable[[], DiscordOAuthClient] | None = None,
) -> Any:
    """Build and configure the FastAPI dashboard application."""
    from fastapi import FastAPI, Query, Request
    from fastapi.responses import (
        FileResponse,
        HTMLResponse,
        JSONResponse,
        PlainTextResponse,
        RedirectResponse,
        Response,
    )

    static_root = Path(frontend_dir) if frontend_dir is not None else DEFAULT_FRONTEND_DIR

    def _current_env() -> Mapping[str, str]:
        return os.environ if env is None else env

    trace_cost_cache = TraceCostCache()

    def _get_lens_client() -> LensClient:
        if lens_client_factory is not None:
            return lens_client_factory()
        settings = load_lens_settings(_current_env())
        return LensClient(settings, trace_cost_cache=trace_cost_cache)

    store_cache: dict[str, Any] = {}

    def _open_store() -> Any:
        if store_factory is not None:
            return store_factory()
        path = resolve_db_path(_current_env())
        if not path or not Path(path).is_file():
            return None
        cached = store_cache.get(path)
        if cached is not None:
            return cached
        from aria.core.store import Store

        opened = Store(path)
        store_cache[path] = opened
        return opened

    github_lookups: dict[str | None, CachingGitHubLookup] = {}
    custom_github_lookup = (
        CachingGitHubLookup(fetcher=github_pr_lookup)
        if github_pr_lookup is not None
        else None
    )

    def _base_github_lookup() -> CachingGitHubLookup:
        if custom_github_lookup is not None:
            return custom_github_lookup
        token = github_token_from_env(_current_env())
        cached = github_lookups.get(token)
        if cached is None:
            cached = caching_github_lookup(token)
            github_lookups[token] = cached
        return cached

    def _github_lookup(*, cache_only: bool = False) -> Callable[[str, int], Mapping[str, Any] | None]:
        base = _base_github_lookup()
        return base.cache_only_view() if cache_only else base

    def _warm_github_pr(repo: str, number: int) -> None:
        try:
            _base_github_lookup()(repo, number, cache_only=False)
        except Exception:
            log.warning("GitHub lookup failed for %s#%s", repo, number)

    def _todo_now() -> Any:
        if clock is not None:
            return clock()
        from datetime import datetime, timezone

        return datetime.now(timezone.utc)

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

    def _worker_restarting_response(err: WorkerRestartingError) -> JSONResponse:
        payload = err.to_payload()
        return _add_security_headers(
            JSONResponse(
                payload,
                status_code=503,
                headers={"Retry-After": str(payload["retry_after"])},
            ),
            is_api=True,
        )

    def _build_todo_from_snapshot(
        snapshot: Mapping[str, Any],
        *,
        cache_only: bool = True,
    ) -> dict[str, Any]:
        env_map = _current_env()
        gid = guild_id_from_env(env_map)
        return build_discord_todo(
            snapshot,
            now=_todo_now(),
            github_lookup=_github_lookup(cache_only=cache_only),
            guild_id=gid,
            cache_only=cache_only,
        )

    def _load_todo(*, cache_only: bool = False) -> dict[str, Any]:
        env_map = _current_env()
        repo = repository_from_env(env_map)
        gid = guild_id_from_env(env_map)
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return unavailable_todo(repo, worker_config_error)
        if worker is not None:
            try:
                return load_discord_todo_from_worker(
                    worker,
                    repo,
                    now=_todo_now(),
                    github_lookup=_github_lookup(cache_only=cache_only),
                    guild_id=gid,
                    cache_only=cache_only,
                )
            except WorkerRestartingError:
                raise
            except WorkerApiError as err:
                log.warning("Dashboard Todo worker API request failed: %s", err)
                return unavailable_todo(repo, f"Worker API unavailable: {err}")
        store = _open_store()
        if store is None:
            return unavailable_todo(
                repo,
                "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN or DASHBOARD_DB_PATH.",
            )
        return load_discord_todo(
            store,
            repo,
            now=_todo_now(),
            github_lookup=_github_lookup(cache_only=cache_only),
            guild_id=gid,
            cache_only=cache_only,
        )

    def _load_insights(days: int) -> dict[str, Any]:
        env_map = _current_env()
        gid = guild_id_from_env(env_map)
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return unavailable_insights(worker_config_error, days=days, guild_id=gid)
        if worker is not None:
            try:
                return load_insights_from_worker(
                    worker,
                    days=days,
                    fallback_guild_id=gid,
                )
            except WorkerRestartingError:
                raise
            except WorkerApiError as err:
                log.warning("Dashboard Insights worker API request failed: %s", err)
                return unavailable_insights(
                    f"Worker API unavailable: {err}",
                    days=days,
                    guild_id=gid,
                )
        store = _open_store()
        if store is None:
            return unavailable_insights(
                "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN or DASHBOARD_DB_PATH.",
                days=days,
                guild_id=gid,
            )
        return load_insights_from_store(
            store,
            days=days,
            guild_id=gid,
            default_members_intent=members_intent_from_env(env_map),
            now=_todo_now(),
        )

    def _load_contributors(params: Mapping[str, Any]) -> dict[str, Any]:
        repo = repository_from_env(_current_env())
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return unavailable_contributors(repo, worker_config_error)
        pagination_kwargs = (
            {"limit": params["limit"], "offset": params["offset"]}
            if params.get("use_offset")
            else {"page": params["page"], "page_size": params["page_size"]}
        )
        if worker is not None:
            try:
                return load_contributors_from_worker(
                    worker,
                    repo,
                    view=params["view"],
                    tier=params["tier"],
                    source=params["source"],
                    link=params["link"],
                    role=params["role"],
                    q=params["q"],
                    sort=params["sort"],
                    order=params["order"],
                    **pagination_kwargs,
                )
            except WorkerRestartingError:
                raise
            except WorkerApiError as err:
                log.warning("Dashboard Contributors worker API request failed: %s", err)
                return unavailable_contributors(repo, f"Worker API unavailable: {err}")
        store = _open_store()
        if store is None:
            return unavailable_contributors(
                repo,
                "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN or DASHBOARD_DB_PATH.",
            )
        return load_contributors_from_store(
            store,
            repo,
            view=params["view"],
            tier=params["tier"],
            source=params["source"],
            link=params["link"],
            role=params["role"],
            q=params["q"],
            sort=params["sort"],
            order=params["order"],
            **pagination_kwargs,
        )

    def _load_contributor_prs(params: Mapping[str, Any]) -> dict[str, Any]:
        repo = repository_from_env(_current_env())
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            raise WorkerApiError(worker_config_error)
        if worker is not None:
            return load_contributor_prs_from_worker(
                worker,
                repo,
                params["key"],
                limit=params["limit"],
                offset=params["offset"],
            )
        store = _open_store()
        if store is None:
            return {
                "repository": repo,
                "contributor_key": params["key"],
                "total": 0,
                "offset": params["offset"],
                "limit": params["limit"],
                "has_more": False,
                "prs": [],
            }
        return load_contributor_prs_from_store(
            store,
            repo,
            params["key"],
            limit=params["limit"],
            offset=params["offset"],
        )

    def _render_contributors_card(params: Mapping[str, Any]) -> tuple[bytes, str] | None:
        from aria.engagement.card import render_monthly_contributors_card_from_data

        env_map = _current_env()
        repo = repository_from_env(env_map)
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            raise WorkerApiError(worker_config_error)
        if worker is not None:
            card_data = load_monthly_card_data_from_worker(
                worker,
                repo,
                month=params["month"],
                limit=params["n"],
            )
        else:
            store = _open_store()
            if store is None:
                return None
            card_data = load_monthly_card_data_from_store(
                store,
                repo,
                month=params["month"],
                limit=params["n"],
                now=_todo_now(),
            )
        _data, png_bytes, filename = render_monthly_contributors_card_from_data(
            card_data,
            size=params["size"],
            avatar_fetcher=card_avatar_fetcher,
        )
        return png_bytes, filename

    def _get_discord_oauth_client() -> DiscordOAuthClient:
        if discord_oauth_client_factory is not None:
            return discord_oauth_client_factory()
        return DiscordOAuthClient()

    def _open_store_for_write() -> Any:
        existing = _open_store()
        if existing is not None:
            return existing
        env_map = _current_env()
        explicit_path = (env_map.get("DASHBOARD_DB_PATH") or env_map.get("ROLES_DB_PATH") or "").strip()
        if not explicit_path:
            return None
        from aria.core.store import Store

        opened = Store(explicit_path)
        store_cache[explicit_path] = opened
        return opened

    def _load_verified_members(params: Mapping[str, Any]) -> dict[str, Any]:
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return unavailable_verified_members(worker_config_error)
        if worker is not None:
            try:
                return load_verified_members_from_worker(
                    worker,
                    q=params["q"],
                    limit=params["limit"],
                    offset=params["offset"],
                )
            except WorkerRestartingError:
                raise
            except WorkerApiError as err:
                log.warning("Dashboard Verified Members worker API request failed: %s", err)
                return unavailable_verified_members(f"Worker API unavailable: {err}")
        store = _open_store()
        if store is None:
            return unavailable_verified_members(
                "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN or DASHBOARD_DB_PATH."
            )
        return load_verified_members_from_store(
            store,
            q=params["q"],
            limit=params["limit"],
            offset=params["offset"],
        )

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
        return _add_security_headers(response, is_api=True)

    def _resolve_verify_settings() -> tuple[Any, WorkerApiClient | None, str | None]:
        worker, worker_config_error = _resolve_worker_client()
        settings = load_discord_verify_settings(
            _current_env(),
            has_worker=worker is not None and worker_config_error is None,
        )
        return settings, worker, worker_config_error

    def _now_epoch_and_iso() -> tuple[float, str]:
        when = _todo_now()
        ts = when.timestamp() if hasattr(when, "timestamp") else float(when)
        iso_str = when.isoformat() if hasattr(when, "isoformat") else str(when)
        return ts, iso_str

    def _complete_discord_verification(
        settings: Any,
        worker: WorkerApiClient | None,
        code: str,
        now_iso: str,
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
            return validation_err or "invalid_user", {}

        record: dict[str, Any] = {
            **cleaned_user,
            "guild_id": settings.guild_id,
            "verified_at": now_iso,
            "updated_at": now_iso,
        }

        if worker is not None and not settings.bot_token:
            res = worker.upsert_verified_member(
                record,
                assign_role=True,
                role_id=settings.verified_role_id,
            )
            role_res = res.get("role_assignment") or {"status": "error", "http_status": 502}
            return "completed", {"member": res.get("member") or record, "role": role_res}

        if worker is not None:
            worker.upsert_verified_member(record, assign_role=False)
            role_res = client.assign_role(
                settings.guild_id,
                cleaned_user["discord_user_id"],
                settings.verified_role_id,
                settings.bot_token,
            )
            if role_res.get("status") == "assigned":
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
        )
        role_res = client.assign_role(
            settings.guild_id,
            cleaned_user["discord_user_id"],
            settings.verified_role_id,
            settings.bot_token,
        )
        if role_res.get("status") == "assigned":
            store.mark_verified_member_role_assigned(
                cleaned_user["discord_user_id"],
                now_iso,
            )
        return "completed", {"member": record, "role": role_res}

    def _require_password_configured(request: Request) -> JSONResponse | HTMLResponse | None:
        if is_password_configured(_current_env()):
            return None
        if request.url.path.startswith("/api/") or request.url.path == "/healthz":
            return _add_security_headers(
                JSONResponse({"detail": _DISABLED_MESSAGE}, status_code=503),
                is_api=True,
            )
        html = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>Aria Dashboard Unavailable</title></head>"
            "<body style='font-family:system-ui,sans-serif;padding:48px;color:#0b2545;'>"
            "<h1>Aria Dashboard Unavailable</h1>"
            "<p>Refusing to serve because <code>DASHBOARD_PASSWORD</code> is not set.</p>"
            "</body></html>"
        )
        return _add_security_headers(HTMLResponse(html, status_code=503), is_api=False)

    def _require_auth(request: Request) -> JSONResponse | None:
        if not is_password_configured(_current_env()):
            return _add_security_headers(
                JSONResponse({"detail": _DISABLED_MESSAGE}, status_code=503),
                is_api=True,
            )
        auth_header = request.headers.get("authorization")
        session_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if is_authenticated(
            authorization=auth_header,
            session_cookie=session_cookie,
            env=_current_env(),
        ):
            return None
        headers: dict[str, str] = {}
        # Omit WWW-Authenticate for XHR calls from the Elm UI so browsers show the Elm login form
        # instead of a native Basic Auth popup, while direct API/curl callers still get the challenge.
        if (request.headers.get("x-requested-with") or "").strip().lower() != "elmdashboard":
            headers["WWW-Authenticate"] = 'Basic realm="Aria Dashboard"'
        return _add_security_headers(
            JSONResponse(
                {"detail": "Authentication required."},
                status_code=401,
                headers=headers,
            ),
            is_api=True,
        )

    app = FastAPI(
        title="Aria PR Review Dashboard",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/healthz")
    async def healthz(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        return _add_security_headers(JSONResponse({"status": "ok"}), is_api=True)

    @app.get("/auth/discord/verify")
    @app.get("/verify")
    async def discord_verify_start(request: Request) -> Any:
        settings, _worker, _worker_err = _resolve_verify_settings()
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
        now_epoch, _now_iso = _now_epoch_and_iso()
        state = create_oauth_state(
            settings.state_secret,
            now=now_epoch,
            ttl_seconds=STATE_TTL_SECONDS,
        )
        authorize_url = build_discord_authorize_url(settings, state)
        response = RedirectResponse(url=authorize_url, status_code=302)
        response.set_cookie(
            key=STATE_COOKIE_NAME,
            value=state,
            max_age=STATE_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request),
            path=STATE_COOKIE_PATH,
        )
        return _add_security_headers(response, is_api=True)

    @app.get("/auth/discord/callback")
    async def discord_verify_callback(
        request: Request,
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

        if error:
            if error.strip().lower() == "access_denied":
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

        now_epoch, now_iso = _now_epoch_and_iso()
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
            )
        except DiscordOAuthError:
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

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        authed = is_authenticated(
            authorization=request.headers.get("authorization"),
            session_cookie=request.cookies.get(SESSION_COOKIE_NAME),
            env=_current_env(),
        )
        return _add_security_headers(JSONResponse({"authenticated": authed}), is_api=True)

    @app.post("/api/auth/login")
    async def auth_login(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        try:
            body = await request.json()
        except ValueError:
            return _add_security_headers(
                JSONResponse({"detail": "Expected JSON body."}, status_code=400),
                is_api=True,
            )
        password = body.get("password") if isinstance(body, dict) else None
        if not verify_password(password, env=_current_env()):
            return _add_security_headers(
                JSONResponse({"detail": "Invalid password."}, status_code=401),
                is_api=True,
            )
        token = create_session_token(env=_current_env())
        response = JSONResponse({"authenticated": True})
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request),
            path="/",
        )
        return _add_security_headers(response, is_api=True)

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return _add_security_headers(response, is_api=True)

    @app.get("/api/dashboard")
    async def get_dashboard(
        request: Request,
        start: str | None = Query(default=None),
        end: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized

        try:
            start_date, end_date, preset = resolve_date_range(start, end)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )

        try:
            client = _get_lens_client()
        except LensConfigError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=503),
                is_api=True,
            )

        try:
            payload = await asyncio.to_thread(
                client.fetch_dashboard,
                start_date,
                end_date,
                preset=preset,
            )
        except LensQueryError as err:
            log.warning("Dashboard Lens query failed: %s", err)
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=502),
                is_api=True,
            )

        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/dataset")
    async def get_dataset(request: Request) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized

        try:
            client = _get_lens_client()
        except LensConfigError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=503),
                is_api=True,
            )

        try:
            payload = await asyncio.to_thread(client.fetch_dataset)
        except LensQueryError as err:
            log.warning("Dataset Lens query failed: %s", err)
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=502),
                is_api=True,
            )

        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/todo")
    async def get_todo(request: Request) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            payload = await asyncio.to_thread(_load_todo)
        except WorkerRestartingError as err:
            log.info("Dashboard Todo worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/insights")
    async def get_insights(
        request: Request,
        days: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            parsed_days = parse_insights_days(days)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        try:
            payload = await asyncio.to_thread(_load_insights, parsed_days)
        except WorkerRestartingError as err:
            log.info("Dashboard Insights worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/verified-members")
    async def get_verified_members(
        request: Request,
        q: str | None = Query(default=None),
        limit: str | None = Query(default=None),
        offset: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            params = parse_verified_members_query(q=q, limit=limit, offset=offset)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        try:
            payload = await asyncio.to_thread(_load_verified_members, params)
        except WorkerRestartingError as err:
            log.info("Dashboard Verified Members worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/verified-members.csv")
    async def get_verified_members_csv(
        request: Request,
        q: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            params = parse_verified_members_query(q=q, limit=MAX_VERIFIED_LIMIT, offset=0)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        try:
            payload = await asyncio.to_thread(_load_verified_members, params)
        except WorkerRestartingError as err:
            log.info("Dashboard Verified Members CSV worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        if not payload.get("available"):
            return _add_security_headers(
                JSONResponse(
                    {"detail": payload.get("detail") or "Verified members database is unavailable."},
                    status_code=503,
                ),
                is_api=True,
            )
        csv_text = render_verified_members_csv(payload.get("members") or [])
        return _add_security_headers(
            Response(
                content=csv_text.encode("utf-8"),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="verified-members.csv"'},
            ),
            is_api=True,
        )

    @app.get("/api/contributors")
    async def get_contributors(
        request: Request,
        view: str | None = Query(default=None),
        tier: str | None = Query(default=None),
        source: str | None = Query(default=None),
        link: str | None = Query(default=None),
        role: str | None = Query(default=None),
        q: str | None = Query(default=None),
        sort: str | None = Query(default=None),
        order: str | None = Query(default=None),
        limit: str | None = Query(default=None),
        offset: str | None = Query(default=None),
        page: str | None = Query(default=None),
        page_size: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            params = parse_contributors_query(
                view=view,
                tier=tier,
                source=source,
                link=link,
                role=role,
                q=q,
                sort=sort,
                order=order,
                limit=limit,
                offset=offset,
                page=page,
                page_size=page_size,
            )
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        try:
            payload = await asyncio.to_thread(_load_contributors, params)
        except WorkerRestartingError as err:
            log.info("Dashboard Contributors worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/contributors/prs")
    async def get_contributor_prs(
        request: Request,
        key: str | None = Query(default=None),
        limit: str | None = Query(default=None),
        offset: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            params = parse_contributor_prs_query(
                key=key,
                limit=limit,
                offset=offset,
            )
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        try:
            payload = await asyncio.to_thread(_load_contributor_prs, params)
        except WorkerRestartingError as err:
            log.info("Dashboard Contributor PRs worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        except WorkerApiError as err:
            log.warning("Dashboard Contributor PRs worker API request failed: %s", err)
            return _add_security_headers(
                JSONResponse({"detail": f"Worker API unavailable: {err}"}, status_code=502),
                is_api=True,
            )
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.get("/api/contributors/card.png")
    async def get_contributors_card_png(
        request: Request,
        month: str | None = Query(default=None),
        n: str | None = Query(default=None),
        size: str | None = Query(default=None),
        download: str | None = Query(default=None),
    ) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        try:
            params = parse_contributor_card_query(
                month=month,
                n=n,
                size=size,
                download=download,
                now=_todo_now(),
            )
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        try:
            rendered = await asyncio.to_thread(_render_contributors_card, params)
        except WorkerRestartingError as err:
            log.info("Dashboard Contributors card worker API restarting (%s)", err.reason_code)
            return _worker_restarting_response(err)
        except WorkerApiError as err:
            log.warning("Dashboard Contributors card worker API request failed: %s", err)
            return _add_security_headers(
                JSONResponse({"detail": f"Worker API unavailable: {err}"}, status_code=502),
                is_api=True,
            )
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        if rendered is None:
            return _add_security_headers(
                JSONResponse(
                    {
                        "detail": (
                            "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN "
                            "or DASHBOARD_DB_PATH."
                        )
                    },
                    status_code=503,
                ),
                is_api=True,
            )
        png_bytes, filename = rendered
        disposition = "attachment" if params["download"] else "inline"
        return _add_security_headers(
            Response(
                content=png_bytes,
                media_type="image/png",
                headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
            ),
            is_api=True,
        )

    async def _read_claim_body(request: Request) -> Any:
        try:
            body = await request.json()
        except ValueError:
            return _add_security_headers(
                JSONResponse({"detail": "Expected JSON body."}, status_code=400),
                is_api=True,
            )
        if not isinstance(body, dict):
            return _add_security_headers(
                JSONResponse({"detail": "Expected JSON body."}, status_code=400),
                is_api=True,
            )
        return body

    def _claim_number(body: Mapping[str, Any]) -> int | None:
        raw = body.get("number")
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            return None
        return raw

    @app.post("/api/todo/claim")
    async def claim_todo(request: Request) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        body = await _read_claim_body(request)
        if not isinstance(body, dict):
            return body
        number = _claim_number(body)
        if number is None:
            return _add_security_headers(
                JSONResponse({"detail": "Pull request number is required."}, status_code=400),
                is_api=True,
            )
        repo = repository_from_env(_current_env())
        from aria.core.store import normalize_claim_name

        try:
            claimed_by = normalize_claim_name(body.get("claimed_by"))
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        when = _todo_now()
        claimed_at = when.isoformat() if hasattr(when, "isoformat") else str(when)
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return _add_security_headers(
                JSONResponse({"detail": worker_config_error}, status_code=503),
                is_api=True,
            )
        if worker is not None:
            try:
                if hasattr(worker, "claim_pr_and_queue"):
                    _claim, snapshot = await asyncio.to_thread(
                        worker.claim_pr_and_queue, repo, number, claimed_by, claimed_at
                    )
                else:
                    await asyncio.to_thread(worker.claim_pr, repo, number, claimed_by, claimed_at)
                    snapshot = None
                if snapshot is not None:
                    payload = await asyncio.to_thread(_build_todo_from_snapshot, snapshot, cache_only=True)
                else:
                    payload = await asyncio.to_thread(_load_todo, cache_only=True)
            except ValueError as err:
                return _add_security_headers(
                    JSONResponse({"detail": str(err)}, status_code=400),
                    is_api=True,
                )
            except WorkerRestartingError as err:
                log.info("Dashboard Todo claim worker API restarting (%s)", err.reason_code)
                return _worker_restarting_response(err)
            except WorkerApiError as err:
                log.warning("Dashboard Todo claim worker API request failed: %s", err)
                return _add_security_headers(
                    JSONResponse({"detail": f"Worker API unavailable: {err}"}, status_code=503),
                    is_api=True,
                )
            return _add_security_headers(JSONResponse(payload), is_api=True)

        store = _open_store()
        if store is None:
            return _add_security_headers(
                JSONResponse(
                    {"detail": "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN or DASHBOARD_DB_PATH to record a claim."},
                    status_code=503,
                ),
                is_api=True,
            )
        try:
            await asyncio.to_thread(store.claim_pr, repo, number, claimed_by, claimed_at)
            payload = await asyncio.to_thread(_load_todo, cache_only=True)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.post("/api/todo/release")
    async def release_todo(request: Request) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        body = await _read_claim_body(request)
        if not isinstance(body, dict):
            return body
        number = _claim_number(body)
        if number is None:
            return _add_security_headers(
                JSONResponse({"detail": "Pull request number is required."}, status_code=400),
                is_api=True,
            )
        repo = repository_from_env(_current_env())
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return _add_security_headers(
                JSONResponse({"detail": worker_config_error}, status_code=503),
                is_api=True,
            )
        if worker is not None:
            try:
                if hasattr(worker, "release_pr_claim_and_queue"):
                    _released, snapshot = await asyncio.to_thread(
                        worker.release_pr_claim_and_queue, repo, number
                    )
                else:
                    await asyncio.to_thread(worker.release_pr_claim, repo, number)
                    snapshot = None
                if snapshot is not None:
                    payload = await asyncio.to_thread(_build_todo_from_snapshot, snapshot, cache_only=True)
                else:
                    payload = await asyncio.to_thread(_load_todo, cache_only=True)
            except ValueError as err:
                return _add_security_headers(
                    JSONResponse({"detail": str(err)}, status_code=400),
                    is_api=True,
                )
            except WorkerRestartingError as err:
                log.info("Dashboard Todo release worker API restarting (%s)", err.reason_code)
                return _worker_restarting_response(err)
            except WorkerApiError as err:
                log.warning("Dashboard Todo release worker API request failed: %s", err)
                return _add_security_headers(
                    JSONResponse({"detail": f"Worker API unavailable: {err}"}, status_code=503),
                    is_api=True,
                )
            return _add_security_headers(JSONResponse(payload), is_api=True)

        store = _open_store()
        if store is None:
            return _add_security_headers(
                JSONResponse(
                    {"detail": "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN or DASHBOARD_DB_PATH to release a claim."},
                    status_code=503,
                ),
                is_api=True,
            )
        await asyncio.to_thread(store.release_pr_claim, repo, number)
        payload = await asyncio.to_thread(_load_todo, cache_only=True)
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.post("/api/todo/card")
    async def update_todo_card_endpoint(request: Request) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        body = await _read_claim_body(request)
        if not isinstance(body, dict):
            return body
        number = _claim_number(body)
        if number is None:
            return _add_security_headers(
                JSONResponse({"detail": "Pull request number is required."}, status_code=400),
                is_api=True,
            )
        repo = repository_from_env(_current_env())
        from aria.core.store import (
            normalize_optional_claim_name,
            normalize_todo_notes,
            normalize_todo_stage,
        )

        card_kwargs: dict[str, Any] = {}
        try:
            if "stage" in body and body.get("stage") is not None:
                card_kwargs["stage"] = normalize_todo_stage(body.get("stage"), allow_empty=True)
            if "claimed_by" in body:
                card_kwargs["claimed_by"] = normalize_optional_claim_name(
                    body.get("claimed_by"),
                    field_name="Assignee",
                )
            if "maintainer" in body:
                card_kwargs["maintainer"] = normalize_optional_claim_name(
                    body.get("maintainer"),
                    field_name="Maintainer",
                )
            if "notes" in body:
                card_kwargs["notes"] = public_notes(normalize_todo_notes(body.get("notes")))
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        if not card_kwargs:
            return _add_security_headers(
                JSONResponse({"detail": "At least one card field is required."}, status_code=400),
                is_api=True,
            )
        when = _todo_now()
        updated_at = when.isoformat() if hasattr(when, "isoformat") else str(when)
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return _add_security_headers(
                JSONResponse({"detail": worker_config_error}, status_code=503),
                is_api=True,
            )
        if worker is not None:
            try:
                if hasattr(worker, "update_todo_card_and_queue"):
                    _card, snapshot = await asyncio.to_thread(
                        worker.update_todo_card_and_queue,
                        repo,
                        number,
                        updated_at=updated_at,
                        **card_kwargs,
                    )
                else:
                    await asyncio.to_thread(
                        worker.update_todo_card,
                        repo,
                        number,
                        updated_at=updated_at,
                        **card_kwargs,
                    )
                    snapshot = None
                if snapshot is not None:
                    payload = await asyncio.to_thread(_build_todo_from_snapshot, snapshot, cache_only=True)
                else:
                    payload = await asyncio.to_thread(_load_todo, cache_only=True)
            except ValueError as err:
                return _add_security_headers(
                    JSONResponse({"detail": str(err)}, status_code=400),
                    is_api=True,
                )
            except WorkerRestartingError as err:
                log.info("Dashboard Todo card update worker API restarting (%s)", err.reason_code)
                return _worker_restarting_response(err)
            except WorkerApiError as err:
                log.warning("Dashboard Todo card update worker API request failed: %s", err)
                return _add_security_headers(
                    JSONResponse({"detail": f"Worker API unavailable: {err}"}, status_code=503),
                    is_api=True,
                )
            return _add_security_headers(JSONResponse(payload), is_api=True)

        store = _open_store()
        if store is None:
            return _add_security_headers(
                JSONResponse(
                    {
                        "detail": (
                            "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN "
                            "or DASHBOARD_DB_PATH to update cards."
                        )
                    },
                    status_code=503,
                ),
                is_api=True,
            )
        try:
            await asyncio.to_thread(
                store.upsert_pr_todo_card,
                repo,
                number,
                updated_at=updated_at,
                **card_kwargs,
            )
            payload = await asyncio.to_thread(_load_todo, cache_only=True)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    @app.post("/api/todo/add")
    async def add_todo_card_endpoint(request: Request) -> Any:
        unauthorized = _require_auth(request)
        if unauthorized is not None:
            return unauthorized
        body = await _read_claim_body(request)
        if not isinstance(body, dict):
            return body
        repo = repository_from_env(_current_env())
        raw_pr = body.get("pr") if "pr" in body else body.get("number")
        from aria.core.store import (
            normalize_optional_claim_name,
            normalize_todo_notes,
            normalize_todo_stage,
        )

        try:
            number = parse_pr_input(raw_pr, repo)
            raw_stage = body.get("stage")
            stage = normalize_todo_stage(raw_stage) if str(raw_stage or "").strip() else "to_test"
            card_kwargs: dict[str, Any] = {"stage": stage}
            if "claimed_by" in body and str(body.get("claimed_by") or "").strip():
                card_kwargs["claimed_by"] = normalize_optional_claim_name(
                    body.get("claimed_by"),
                    field_name="Assignee",
                )
            if "maintainer" in body and str(body.get("maintainer") or "").strip():
                card_kwargs["maintainer"] = normalize_optional_claim_name(
                    body.get("maintainer"),
                    field_name="Maintainer",
                )
            if "notes" in body and str(body.get("notes") or "").strip():
                card_kwargs["notes"] = public_notes(normalize_todo_notes(body.get("notes")))
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        when = _todo_now()
        updated_at = when.isoformat() if hasattr(when, "isoformat") else str(when)
        worker, worker_config_error = _resolve_worker_client()
        if worker_config_error is not None:
            return _add_security_headers(
                JSONResponse({"detail": worker_config_error}, status_code=503),
                is_api=True,
            )
        if worker is not None:
            try:
                if hasattr(worker, "add_todo_card_and_queue"):
                    _card, snapshot = await asyncio.to_thread(
                        worker.add_todo_card_and_queue,
                        repo,
                        number,
                        updated_at=updated_at,
                        **card_kwargs,
                    )
                else:
                    await asyncio.to_thread(
                        worker.add_todo_card,
                        repo,
                        number,
                        updated_at=updated_at,
                        **card_kwargs,
                    )
                    snapshot = None
                await asyncio.to_thread(_warm_github_pr, repo, number)
                if snapshot is not None:
                    payload = await asyncio.to_thread(_build_todo_from_snapshot, snapshot, cache_only=True)
                else:
                    payload = await asyncio.to_thread(_load_todo, cache_only=True)
            except ValueError as err:
                return _add_security_headers(
                    JSONResponse({"detail": str(err)}, status_code=400),
                    is_api=True,
                )
            except WorkerRestartingError as err:
                log.info("Dashboard Todo add worker API restarting (%s)", err.reason_code)
                return _worker_restarting_response(err)
            except WorkerApiError as err:
                log.warning("Dashboard Todo add worker API request failed: %s", err)
                return _add_security_headers(
                    JSONResponse({"detail": f"Worker API unavailable: {err}"}, status_code=503),
                    is_api=True,
                )
            return _add_security_headers(JSONResponse(payload), is_api=True)

        store = _open_store()
        if store is None:
            return _add_security_headers(
                JSONResponse(
                    {
                        "detail": (
                            "No contributor database found. Set WORKER_API_URL + INTERNAL_API_TOKEN "
                            "or DASHBOARD_DB_PATH to add PRs."
                        )
                    },
                    status_code=503,
                ),
                is_api=True,
            )
        try:
            await asyncio.to_thread(
                store.upsert_pr_todo_card,
                repo,
                number,
                source="manual",
                updated_at=updated_at,
                **card_kwargs,
            )
            await asyncio.to_thread(_warm_github_pr, repo, number)
            payload = await asyncio.to_thread(_load_todo, cache_only=True)
        except ValueError as err:
            return _add_security_headers(
                JSONResponse({"detail": str(err)}, status_code=400),
                is_api=True,
            )
        return _add_security_headers(JSONResponse(payload), is_api=True)

    def _static_file(request: Request, filename: str, media_type: str) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        asset = static_root / filename
        if not asset.is_file():
            return _add_security_headers(
                PlainTextResponse(f"{filename} is missing.", status_code=404),
                is_api=False,
            )
        return _add_security_headers(FileResponse(asset, media_type=media_type), is_api=False)

    @app.get("/logo.png")
    async def logo_png(request: Request) -> Any:
        return _static_file(request, "logo.png", "image/png")

    @app.get("/favicon.png")
    async def favicon_png(request: Request) -> Any:
        return _static_file(request, "favicon.png", "image/png")

    @app.get("/train.gif")
    async def train_gif(request: Request) -> Any:
        return _static_file(request, "train.gif", "image/gif")

    @app.get("/")
    async def index(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        index_file = static_root / "index.html"
        if not index_file.is_file():
            return _add_security_headers(
                PlainTextResponse("Frontend index.html is missing.", status_code=503),
                is_api=False,
            )
        return _add_security_headers(FileResponse(index_file, media_type="text/html; charset=utf-8"), is_api=False)

    @app.get("/main.js")
    async def frontend_js(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        js_file = static_root / "main.js"
        if not js_file.is_file():
            return _add_security_headers(
                PlainTextResponse(
                    "Frontend bundle main.js is not built yet. Run `bash dashboard/render_build.sh`.",
                    status_code=503,
                ),
                is_api=False,
            )
        return _add_security_headers(
            FileResponse(js_file, media_type="application/javascript; charset=utf-8"),
            is_api=False,
        )

    @app.get("/styles.css")
    async def frontend_css(request: Request) -> Any:
        disabled = _require_password_configured(request)
        if disabled is not None:
            return disabled
        css_file = static_root / "styles.css"
        if not css_file.is_file():
            return _add_security_headers(
                PlainTextResponse("Frontend stylesheet styles.css is missing.", status_code=404),
                is_api=False,
            )
        return _add_security_headers(
            FileResponse(css_file, media_type="text/css; charset=utf-8"),
            is_api=False,
        )

    return app


try:
    app = create_app()
except ImportError:
    app = None
