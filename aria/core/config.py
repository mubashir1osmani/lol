from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aria.engagement.roles import DEFAULT_ROLE_NAMES, ROLE_ID_ENV, ROLE_KEYS, ROLE_NAME_ENV


# Anthropic retired these model IDs on 2026-11-30 (calls now return
# ``not_found_error``). Remap stale env values instead of failing every review.
RETIRED_MODEL_REPLACEMENTS = {
    "claude-sonnet-4-5": "claude-sonnet-5-5",
    "claude-sonnet-4-5-20250929": "claude-sonnet-5-5",
}


def replace_retired_model(model: str, name: str = "model") -> str:
    """Return ``model`` with a retired model ID swapped for its replacement (provider prefix kept)."""
    value = (model or "").strip()
    prefix, sep, base = value.rpartition("/")
    replacement = RETIRED_MODEL_REPLACEMENTS.get(base.lower())
    if not replacement:
        return value
    new_value = f"{prefix}{sep}{replacement}"
    logging.warning("%s=%s is retired; using %s instead", name, value, new_value)
    return new_value

# Same accounts as reviews.DEFAULT_REVIEW_BOTS. Kept here so config does not
# import the review modules (those import the poller, which imports config).
_DEFAULT_REVIEW_BOTS = ("cursor[bot]", "greptile-apps[bot]", "veria-ai[bot]")
_DEFAULT_KG_BUILD_MODE = "download"
_DEFAULT_KG_MANIFEST_URL = (
    "https://github.com/mubashir1osmani/lol/releases/download/"
    "litellm-kg-latest/litellm_kg_manifest.json"
)
_DEFAULT_KG_ARTIFACT_URL = (
    "https://github.com/mubashir1osmani/lol/releases/download/"
    "litellm-kg-latest/litellm_kg.db.gz"
)


def load_dotenv(path: str = ".env") -> None:
    """Load a conventional KEY=VALUE .env file without dependencies."""
    env_file = Path(path)
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _required(name: str, env: dict[str, str]) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def is_discord_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[1-9][0-9]{0,19}", value) is not None
        and int(value) < 2**64
    )


def _channel_id(name: str, env: dict[str, str]) -> str:
    value = _required(name, env)
    if not is_discord_id(value):
        raise ValueError(f"{name} must be a Discord channel ID")
    return value


@dataclass(frozen=True)
class Config:
    discord_token: str = field(repr=False)
    contributions_channel_id: str
    announcements_channel_id: str
    github_repository: str = "BerriAI/litellm"
    github_token: str | None = field(default=None, repr=False)
    poll_interval_seconds: float = 300
    state_file: str = ".data/contributors.json"
    github_discord_map: dict[str, str] = field(default_factory=dict)
    announcements_enabled: bool = True
    roundup_timezone: str = "America/Toronto"
    roundup_time: str = "09:00"
    contributor_roles_enabled: bool = False
    discord_guild_id: str | None = None
    discord_application_id: str | None = None
    discord_public_key: str | None = field(default=None, repr=False)
    github_oauth_client_id: str | None = None
    github_oauth_client_secret: str | None = field(default=None, repr=False)
    github_webhook_secret: str | None = field(default=None, repr=False)
    github_oauth_redirect_uri: str | None = None
    role_announcements_channel_id: str | None = None
    roles_announce_enabled: bool = False
    discord_invite_url: str | None = None
    pr_comment_invites_enabled: bool = False
    merge_shoutouts_enabled: bool = True
    http_host: str = "0.0.0.0"
    http_port: int = 8080
    roles_db_path: str = ".data/contributor_roles.db"
    role_ids: dict[str, str] = field(default_factory=dict)
    role_names: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ROLE_NAMES))
    backfill_since: str = "2023-01-01T00:00:00+00:00"
    pr_review_enabled: bool = False
    review_channel_ids: tuple[str, ...] = ()
    review_model: str = ""
    review_strong_model: str = ""
    review_standard_model: str = ""
    review_fallback_model: str = ""
    review_bot_logins: tuple[str, ...] = ()
    review_maintainer_role_id: str | None = None
    review_cooldown_seconds: int = 600
    review_webhook_recheck: bool = False
    review_boot_recovery: bool = True
    review_require_ask: bool = False
    review_classify: bool = False
    review_watch_all_channels: bool = True
    review_max_steps: int = 0
    review_usage_cap: int = 0
    review_max_cost_usd: float = 1.0
    review_hard_max_cost_usd: float = 4.0
    review_cost_per_file_usd: float = 0.06
    review_cost_per_100_lines_usd: float = 0.05
    review_cost_per_subsystem_usd: float = 0.10
    review_cost_risk_area_usd: float = 0.15
    review_timeout_seconds: int = 600
    review_daily_run_budget: int = 0
    review_followup_cooldown_seconds: int = 45
    review_classifier_model: str = ""
    review_agent_tracing: bool | None = None
    ack_reactions: tuple[str, ...] | None = None
    github_actor_token: str | None = field(default=None, repr=False)
    review_trigger_comments: tuple[tuple[str, str], ...] = ()
    review_post_summary: bool = False
    review_dry_run: bool = False
    review_trigger_poll_seconds: int = 120
    review_trigger_wait_seconds: int = 1200
    review_trigger_hourly_limit: int = 4
    merged_weekly_enabled: bool = True
    maintainer_logins: tuple[str, ...] = ()
    merged_weekday: int = 4
    merged_time: str = "10:00"
    merged_timezone: str = "America/Toronto"
    weekly_repost_once: str | None = None
    answers_enabled: bool = True
    typesafe_api_key: str | None = field(default=None, repr=False)
    review_decision_model: str = "jev-latest"
    decision_reply_threshold: float = 0.7
    fast_model: str = "anthropic/claude-haiku-4-5"
    match_model: str = ""
    discord_members_intent: bool = False
    bot_status_text: str = "skedaddling 🏃‍♂️"
    bot_status_rotate: bool = False
    pr_board_project_id: str | None = None
    pr_board_owner: str | None = None
    pr_board_number: int | None = None
    pr_board_sync_seconds: int = 600
    pr_board_status_field: str = "Status"
    roles_daily_time: str = "10:00"
    roles_backfill_on_boot: bool = False
    support_agent_channel_ids: tuple[str, ...] = ()
    support_agent_exclude_channel_ids: tuple[str, ...] = ()
    support_agent_model: str = ""
    support_kb_refresh_hours: int = 12
    support_repro_enabled: bool = True
    support_repro_backend: str = "auto"
    support_repro_sandbox_plan: str = "1c-2g"
    support_repro_timeout_seconds: int = 90
    support_repro_max_runs: int = 2
    support_repro_memory_mb: int = 256
    support_max_cost_usd: float = 0.25
    review_lifecycle_poll_seconds: int = 600
    review_commit_poll_seconds: int = 180
    litellm_mirror_path: str = ""
    e2e_sandbox_enabled: bool = False
    render_api_key: str | None = field(default=None, repr=False)
    render_workspace_id: str | None = field(default=None, repr=False)
    e2e_sandbox_plan: str = "4c-8g"
    e2e_max_concurrent: int = 2
    e2e_sandbox_timeout_seconds: int = 900
    e2e_install_timeout_seconds: int = 600
    e2e_boot_timeout_seconds: int = 120
    e2e_requests_timeout_seconds: int = 120
    e2e_tests_timeout_seconds: int = 300
    e2e_review_timeout_seconds: int = 180
    e2e_snapshot_name: str = "aria-e2e-base-main"
    e2e_snapshot_time: str = "04:00"
    e2e_snapshot_ttl_seconds: int = 604800
    e2e_sweep_interval_seconds: int = 3600
    e2e_judge_model: str = "anthropic/claude-opus-5-5"
    internal_api_token: str | None = field(default=None, repr=False)
    aria_eval_token: str | None = field(default=None, repr=False)
    eval_ignore_live_gate: bool = False
    internal_api_port: int = 10000
    kg_enabled: bool = False
    kg_db_path: str = ".data/litellm_kg.db"
    kg_refresh_hours: int = 24
    kg_branch: str = "main"
    kg_build_mode: str = _DEFAULT_KG_BUILD_MODE
    kg_manifest_url: str = _DEFAULT_KG_MANIFEST_URL
    kg_artifact_url: str = _DEFAULT_KG_ARTIFACT_URL
    contributor_infer_threshold: float = 0.70
    contributor_metrics_refresh_seconds: int = 21600
    contributor_github_sync_seconds: int = 86400
    contributor_card_image_model: str = ""
    contributor_card_cache_dir: str = ".data/contributor_cards"
    discord_verified_role_id: str | None = None
    discord_unverified_role_id: str | None = None
    discord_verify_url: str | None = None
    spam_moderation_enabled: bool = True
    spam_moderation_max_warnings: int = 3
    spam_moderation_model: str = ""
    spam_moderation_min_confidence: float = 0.85

    @property
    def kg_active(self) -> bool:
        return bool(self.kg_enabled) and Path(self.kg_db_path).is_file()

    @property
    def discord_verify_panel_enabled(self) -> bool:
        return bool(self.discord_guild_id and self.discord_verify_url)

    @property
    def discord_grandfather_enabled(self) -> bool:
        return bool(self.discord_guild_id and self.discord_verified_role_id)

    @property
    def e2e_sandbox_active(self) -> bool:
        return bool(self.e2e_sandbox_enabled and self.render_api_key)

    @property
    def github_oauth_enabled(self) -> bool:
        return bool(
            self.github_oauth_client_id
            and self.github_oauth_client_secret
            and self.github_oauth_redirect_uri
        )

    @property
    def pr_board_enabled(self) -> bool:
        return bool(self.pr_board_project_id) or (
            bool(self.pr_board_owner) and self.pr_board_number is not None
        )

    @property
    def effective_github_token(self) -> str | None:
        return self.github_token or self.github_actor_token

    @property
    def scope(self) -> dict[str, str]:
        return {
            "repository": self.github_repository.lower(),
            "contributions_channel_id": self.contributions_channel_id,
            "announcements_channel_id": self.announcements_channel_id,
        }


def get_config(env: dict[str, str] | None = None) -> Config:
    values = dict(os.environ if env is None else env)
    token = _required("DISCORD_BOT_TOKEN", values)
    source = _channel_id("OSS_CONTRIBUTIONS_CHANNEL_ID", values)
    destination = _channel_id("ANNOUNCEMENTS_CHANNEL_ID", values)
    if source == destination:
        raise ValueError("The contributions and announcements channels must differ")

    repository = values.get("GITHUB_REPOSITORY", "BerriAI/litellm").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GITHUB_REPOSITORY must look like owner/repository")
    try:
        interval = float(values.get("POLL_INTERVAL_MINUTES", "5")) * 60
    except ValueError as error:
        raise ValueError("POLL_INTERVAL_MINUTES must be a positive number") from error
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("POLL_INTERVAL_MINUTES must be a positive number")

    try:
        mapping = json.loads(values.get("GITHUB_DISCORD_MAP", "{}").strip() or "{}")
    except json.JSONDecodeError as error:
        raise ValueError("GITHUB_DISCORD_MAP must be a JSON object") from error
    if not isinstance(mapping, dict) or any(
        not re.fullmatch(r"[A-Za-z0-9-]+(?:\[bot\])?", login)
        or not is_discord_id(discord_id)
        for login, discord_id in mapping.items()
    ):
        raise ValueError("GITHUB_DISCORD_MAP must map GitHub usernames to Discord ID strings")
    timezone = values.get("ROUNDUP_TIMEZONE", "America/Toronto").strip()
    try:
        ZoneInfo(timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError("ROUNDUP_TIMEZONE must be an installed IANA timezone") from error
    roundup_time = values.get("ROUNDUP_TIME", "09:00").strip()
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", roundup_time):
        raise ValueError("ROUNDUP_TIME must be HH:MM (24-hour time)")

    enabled = values.get("ANNOUNCEMENTS_ENABLED", "true").strip().lower()
    if enabled not in {"true", "false"}:
        raise ValueError("ANNOUNCEMENTS_ENABLED must be true or false")

    roles_enabled = _flag(values, "CONTRIBUTOR_ROLES_ENABLED", False)
    review_enabled = _flag(values, "PR_REVIEW_ENABLED", False)
    discord_verified_role_id = _optional_discord_id(values, "DISCORD_VERIFIED_ROLE_ID")
    discord_unverified_role_id = _optional_discord_id(values, "DISCORD_UNVERIFIED_ROLE_ID")
    if (
        discord_verified_role_id
        and discord_unverified_role_id
        and discord_verified_role_id == discord_unverified_role_id
    ):
        raise ValueError("DISCORD_UNVERIFIED_ROLE_ID must differ from DISCORD_VERIFIED_ROLE_ID")
    members_intent = _flag(
        values,
        "DISCORD_MEMBERS_INTENT",
        roles_enabled or bool(discord_unverified_role_id),
    )
    bind_host, bind_port = _http_bind(values)
    role_settings = _role_settings(values) if roles_enabled else None
    review_settings = _review_settings(values) if review_enabled else None
    discord_guild_id = (
        (role_settings or {}).get("discord_guild_id")
        or (review_settings or {}).get("discord_guild_id")
        or _optional_discord_id(values, "DISCORD_GUILD_ID")
    )
    discord_application_id = (
        (review_settings or {}).get("discord_application_id")
        or (role_settings or {}).get("discord_application_id")
        or _optional_discord_id(values, "DISCORD_APPLICATION_ID")
    )
    discord_public_key = (
        (review_settings or {}).get("discord_public_key")
        or (role_settings or {}).get("discord_public_key")
        or (values.get("DISCORD_PUBLIC_KEY", "").strip() or None)
    )
    webhook_secret = (
        (review_settings or {}).get("github_webhook_secret")
        or (role_settings or {}).get("github_webhook_secret")
    )

    actor_token = values.get("GITHUB_ACTOR_TOKEN", "").strip() or None
    github_token = values.get("GITHUB_TOKEN", "").strip() or actor_token
    board_project_id, board_owner, board_number = _pr_board_target(values)
    board_status_field = values.get("PR_BOARD_STATUS_FIELD", "").strip() or "Status"
    if len(board_status_field) > 80 or any(ch in board_status_field for ch in "\r\n"):
        raise ValueError("PR_BOARD_STATUS_FIELD must be a single-line field name")
    match_model = values.get("MATCH_MODEL", "").strip()
    if match_model and not re.fullmatch(r"[A-Za-z0-9_./:+-]{1,200}", match_model):
        raise ValueError("MATCH_MODEL must be a LiteLLM model name, like anthropic/claude-sonnet-5-5")
    match_model = replace_retired_model(match_model, "MATCH_MODEL")
    support_channels = _optional_channel_ids(values, "SUPPORT_AGENT_CHANNEL_IDS")
    support_exclude_channels = _optional_channel_ids(values, "SUPPORT_AGENT_EXCLUDE_CHANNEL_IDS")
    support_model = values.get("SUPPORT_AGENT_MODEL", "").strip()
    if support_model and not re.fullmatch(r"[A-Za-z0-9_./:+-]{1,200}", support_model):
        raise ValueError("SUPPORT_AGENT_MODEL must be a LiteLLM model name, like anthropic/claude-sonnet-5-5")
    support_model = replace_retired_model(support_model, "SUPPORT_AGENT_MODEL")
    support_kb_refresh_hours = _bounded_int(values, "SUPPORT_KB_REFRESH_HOURS", 12, 1, 168)
    support_repro_enabled = _flag(values, "SUPPORT_REPRO_ENABLED", True)
    support_repro_backend = (values.get("SUPPORT_REPRO_BACKEND", "").strip() or "auto").lower()
    if support_repro_backend not in {"auto", "render", "subprocess"}:
        raise ValueError("SUPPORT_REPRO_BACKEND must be one of: auto, render, subprocess")
    support_repro_sandbox_plan = values.get("SUPPORT_REPRO_SANDBOX_PLAN", "").strip() or "1c-2g"
    if support_repro_sandbox_plan not in {"1c-2g", "2c-4g", "4c-8g"}:
        raise ValueError("SUPPORT_REPRO_SANDBOX_PLAN must be one of: 1c-2g, 2c-4g, 4c-8g")
    support_repro_timeout_seconds = _bounded_int(values, "SUPPORT_REPRO_TIMEOUT_SECONDS", 90, 15, 120)
    support_repro_max_runs = _bounded_int(values, "SUPPORT_REPRO_MAX_RUNS", 2, 1, 3)
    support_repro_memory_mb = _bounded_int(values, "SUPPORT_REPRO_MEMORY_MB", 256, 128, 1024)
    support_max_cost_usd = _optional_cost_usd(values, "SUPPORT_MAX_COST_USD", 0.25)
    review_lifecycle_poll_seconds = _bounded_int(values, "REVIEW_LIFECYCLE_POLL_SECONDS", 600, 60, 86400)
    review_commit_poll_seconds = _bounded_int(values, "REVIEW_COMMIT_POLL_SECONDS", 180, 60, 86400)
    e2e_sandbox_enabled = _flag(values, "E2E_SANDBOX_ENABLED", False)
    render_api_key = values.get("RENDER_API_KEY", "").strip() or None
    render_workspace_id = values.get("RENDER_WORKSPACE_ID", "").strip() or None
    e2e_sandbox_plan = values.get("E2E_SANDBOX_PLAN", "").strip() or "4c-8g"
    if e2e_sandbox_plan not in {"1c-2g", "2c-4g", "4c-8g", "8c-16g"}:
        raise ValueError("E2E_SANDBOX_PLAN must be one of: 1c-2g, 2c-4g, 4c-8g, 8c-16g")
    e2e_max_concurrent = _bounded_int(values, "E2E_MAX_CONCURRENT", 2, 1, 4)
    e2e_sandbox_timeout_seconds = _bounded_int(values, "E2E_SANDBOX_TIMEOUT_SECONDS", 900, 120, 3600)
    e2e_install_timeout_seconds = _bounded_int(values, "E2E_INSTALL_TIMEOUT_SECONDS", 600, 60, 2400)
    e2e_boot_timeout_seconds = _bounded_int(values, "E2E_BOOT_TIMEOUT_SECONDS", 120, 30, 600)
    e2e_requests_timeout_seconds = _bounded_int(values, "E2E_REQUESTS_TIMEOUT_SECONDS", 120, 30, 600)
    e2e_tests_timeout_seconds = _bounded_int(values, "E2E_TESTS_TIMEOUT_SECONDS", 300, 30, 1200)
    e2e_review_timeout_seconds = _bounded_int(values, "E2E_REVIEW_TIMEOUT_SECONDS", 180, 30, 600)
    e2e_snapshot_name = values.get("E2E_SNAPSHOT_NAME", "").strip() or "aria-e2e-base-main"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", e2e_snapshot_name) or e2e_snapshot_name.startswith("snp-"):
        raise ValueError("E2E_SNAPSHOT_NAME must be 1-80 safe characters and cannot start with snp-")
    e2e_snapshot_time = _clock(values, "E2E_SNAPSHOT_TIME", "04:00")
    e2e_snapshot_ttl_seconds = _bounded_int(values, "E2E_SNAPSHOT_TTL_SECONDS", 604800, 3600, 2592000)
    e2e_sweep_interval_seconds = _bounded_int(values, "E2E_SWEEP_INTERVAL_SECONDS", 3600, 300, 86400)
    e2e_judge_model = _optional_model(values, "E2E_JUDGE_MODEL") or "anthropic/claude-opus-5-5"
    raw_internal_token = values.get("INTERNAL_API_TOKEN", "").strip()
    internal_api_token = (
        _secret("INTERNAL_API_TOKEN", values, minimum=8) if raw_internal_token else None
    )
    raw_eval_token = values.get("ARIA_EVAL_TOKEN", "").strip()
    aria_eval_token = (
        _secret("ARIA_EVAL_TOKEN", values, minimum=8) if raw_eval_token else None
    )
    internal_api_port = _bounded_int(values, "INTERNAL_API_PORT", 10000, 1, 65535)
    if (internal_api_token or aria_eval_token) and bind_port == internal_api_port:
        bind_port = _resolve_http_port_collision(values, internal_api_port)
    kg_enabled = _flag(values, "KG_ENABLED", False)
    kg_db_path = values.get("KG_DB_PATH", "").strip() or ".data/litellm_kg.db"
    if kg_db_path == ":memory:" or "\x00" in kg_db_path:
        raise ValueError("KG_DB_PATH must be a file path")
    kg_refresh_hours = _bounded_int(values, "KG_REFRESH_HOURS", 24, 1, 168)
    kg_branch = values.get("KG_BRANCH", "").strip() or "main"
    if not re.fullmatch(r"[A-Za-z0-9_./-]{1,120}", kg_branch):
        raise ValueError("KG_BRANCH must be a valid git branch name")
    kg_build_mode = (values.get("KG_BUILD_MODE", "").strip() or _DEFAULT_KG_BUILD_MODE).lower()
    if kg_build_mode not in {"download", "local"}:
        raise ValueError("KG_BUILD_MODE must be 'download' or 'local'")
    kg_manifest_url = _https_url(
        "KG_MANIFEST_URL",
        values.get("KG_MANIFEST_URL", "").strip() or _DEFAULT_KG_MANIFEST_URL,
    )
    kg_artifact_url = _https_url(
        "KG_ARTIFACT_URL",
        values.get("KG_ARTIFACT_URL", "").strip() or _DEFAULT_KG_ARTIFACT_URL,
    )
    contributor_infer_threshold = _bounded_float(
        values,
        "CONTRIBUTOR_INFER_THRESHOLD",
        0.70,
        0.10,
        0.99,
    )
    contributor_metrics_refresh_seconds = _bounded_int(
        values,
        "CONTRIBUTOR_METRICS_REFRESH_SECONDS",
        21600,
        300,
        86400,
    )
    contributor_github_sync_seconds = _bounded_int(
        values,
        "CONTRIBUTOR_GITHUB_SYNC_SECONDS",
        86400,
        300,
        604800,
    )
    # Retained for backward compatibility with existing .env files (card background is rendered procedurally).
    contributor_card_image_model = values.get("CONTRIBUTOR_CARD_IMAGE_MODEL", "").strip() or ""
    contributor_card_cache_dir = values.get("CONTRIBUTOR_CARD_CACHE_DIR", "").strip() or ".data/contributor_cards"
    if "\x00" in contributor_card_cache_dir:
        raise ValueError("CONTRIBUTOR_CARD_CACHE_DIR must be a valid directory path")
    discord_verify_url = _optional_discord_verify_url(values)
    spam_moderation_enabled = _flag(values, "SPAM_MODERATION_ENABLED", True)
    spam_moderation_max_warnings = _bounded_int(
        values,
        "SPAM_MODERATION_MAX_WARNINGS",
        3,
        0,
        20,
    )
    spam_moderation_model = _optional_model(values, "SPAM_MODERATION_MODEL")
    spam_moderation_min_confidence = _bounded_float(
        values,
        "SPAM_MODERATION_MIN_CONFIDENCE",
        0.85,
        0.0,
        1.0,
    )

    return Config(
        discord_token=token,
        contributions_channel_id=source,
        announcements_channel_id=destination,
        github_repository=repository,
        github_token=github_token,
        poll_interval_seconds=interval,
        state_file=values.get("STATE_FILE", "").strip() or ".data/contributors.json",
        github_discord_map={login.lower(): user_id for login, user_id in mapping.items()},
        announcements_enabled=enabled == "true",
        roundup_timezone=timezone,
        roundup_time=roundup_time,
        contributor_roles_enabled=roles_enabled,
        discord_guild_id=discord_guild_id,
        discord_application_id=discord_application_id,
        discord_public_key=discord_public_key,
        github_oauth_client_id=None if role_settings is None else role_settings["github_oauth_client_id"],
        github_oauth_client_secret=None if role_settings is None else role_settings["github_oauth_client_secret"],
        github_webhook_secret=webhook_secret,
        github_oauth_redirect_uri=None if role_settings is None else role_settings["github_oauth_redirect_uri"],
        role_announcements_channel_id=None if role_settings is None else role_settings["role_announcements_channel_id"],
        roles_announce_enabled=False if role_settings is None else role_settings["roles_announce_enabled"],
        discord_invite_url=None if role_settings is None else role_settings["discord_invite_url"],
        pr_comment_invites_enabled=False if role_settings is None else role_settings["pr_comment_invites_enabled"],
        merge_shoutouts_enabled=True if role_settings is None else role_settings["merge_shoutouts_enabled"],
        http_host=bind_host,
        http_port=bind_port,
        roles_db_path=values.get("ROLES_DB_PATH", "").strip() or ".data/contributor_roles.db",
        role_ids={} if role_settings is None else role_settings["role_ids"],
        role_names=dict(DEFAULT_ROLE_NAMES) if role_settings is None else role_settings["role_names"],
        backfill_since="2023-01-01T00:00:00+00:00" if role_settings is None else role_settings["backfill_since"],
        pr_review_enabled=review_enabled,
        review_channel_ids=() if review_settings is None else review_settings["review_channel_ids"],
        review_model="" if review_settings is None else review_settings["review_model"],
        review_strong_model=_optional_model(values, "REVIEW_STRONG_MODEL") if review_settings is None else review_settings["review_strong_model"],
        review_standard_model=_optional_model(values, "REVIEW_STANDARD_MODEL") if review_settings is None else review_settings["review_standard_model"],
        review_fallback_model=_optional_model(values, "REVIEW_FALLBACK_MODEL") if review_settings is None else review_settings["review_fallback_model"],
        review_bot_logins=() if review_settings is None else review_settings["review_bot_logins"],
        review_maintainer_role_id=None if review_settings is None else review_settings["review_maintainer_role_id"],
        review_cooldown_seconds=600 if review_settings is None else review_settings["review_cooldown_seconds"],
        review_webhook_recheck=False if review_settings is None else review_settings["review_webhook_recheck"],
        review_boot_recovery=_flag(values, "REVIEW_BOOT_RECOVERY", True),
        review_require_ask=False if review_settings is None else review_settings["review_require_ask"],
        review_classify=False if review_settings is None else review_settings["review_classify"],
        review_watch_all_channels=True if review_settings is None else review_settings["review_watch_all_channels"],
        review_max_steps=0 if review_settings is None else review_settings["review_max_steps"],
        review_usage_cap=0 if review_settings is None else review_settings["review_usage_cap"],
        review_max_cost_usd=(
            _review_cost_usd(values, hard_cap=_review_hard_max_cost_usd(values))
            if review_settings is None
            else review_settings["review_max_cost_usd"]
        ),
        review_hard_max_cost_usd=(
            _review_hard_max_cost_usd(values)
            if review_settings is None
            else review_settings["review_hard_max_cost_usd"]
        ),
        review_cost_per_file_usd=(
            _bounded_float(values, "REVIEW_COST_PER_FILE_USD", 0.06, 0.0, 2.0)
            if review_settings is None
            else review_settings["review_cost_per_file_usd"]
        ),
        review_cost_per_100_lines_usd=(
            _bounded_float(values, "REVIEW_COST_PER_100_LINES_USD", 0.05, 0.0, 2.0)
            if review_settings is None
            else review_settings["review_cost_per_100_lines_usd"]
        ),
        review_cost_per_subsystem_usd=(
            _bounded_float(values, "REVIEW_COST_PER_SUBSYSTEM_USD", 0.10, 0.0, 2.0)
            if review_settings is None
            else review_settings["review_cost_per_subsystem_usd"]
        ),
        review_cost_risk_area_usd=(
            _bounded_float(values, "REVIEW_COST_RISK_AREA_USD", 0.15, 0.0, 2.0)
            if review_settings is None
            else review_settings["review_cost_risk_area_usd"]
        ),
        review_timeout_seconds=600 if review_settings is None else review_settings["review_timeout_seconds"],
        review_daily_run_budget=0 if review_settings is None else review_settings["review_daily_run_budget"],
        review_followup_cooldown_seconds=45 if review_settings is None else review_settings["review_followup_cooldown_seconds"],
        review_classifier_model="" if review_settings is None else review_settings["review_classifier_model"],
        review_agent_tracing=None if review_settings is None else review_settings["review_agent_tracing"],
        ack_reactions=None if review_settings is None else review_settings["ack_reactions"],
        github_actor_token=values.get("GITHUB_ACTOR_TOKEN", "").strip() or None,
        review_trigger_comments=_trigger_comments(values),
        review_post_summary=_flag(values, "REVIEW_POST_SUMMARY", False),
        review_dry_run=_flag(values, "REVIEW_DRY_RUN", False),
        review_trigger_poll_seconds=_bounded_int(values, "REVIEW_TRIGGER_POLL_SECONDS", 120, 30, 600),
        review_trigger_wait_seconds=_bounded_int(values, "REVIEW_TRIGGER_WAIT_SECONDS", 1200, 0, 3600),
        review_trigger_hourly_limit=_bounded_int(values, "REVIEW_TRIGGER_HOURLY_LIMIT", 4, 1, 20),
        merged_weekly_enabled=_flag(values, "MERGED_WEEKLY_ENABLED", True),
        maintainer_logins=_logins(values, "MAINTAINER_GITHUB_LOGINS"),
        merged_weekday=_weekday(values),
        merged_time=_clock(values, "MERGED_POST_TIME", "10:00"),
        merged_timezone=_timezone(values),
        weekly_repost_once=_optional_iso_week(values, "WEEKLY_REPOST_ONCE"),
        answers_enabled=_flag(values, "ANSWERS_ENABLED", True),
        typesafe_api_key=values.get("TYPESAFE_API_KEY", "").strip() or None,
        review_decision_model=values.get("REVIEW_DECISION_MODEL", "").strip() or "jev-latest",
        decision_reply_threshold=_threshold(values),
        fast_model=values.get("REVIEW_FAST_MODEL", "").strip() or "anthropic/claude-haiku-4-5",
        match_model=match_model,
        discord_members_intent=members_intent,
        bot_status_text=(values.get("BOT_STATUS_TEXT", "").strip() or "skedaddling 🏃‍♂️")[:128],
        bot_status_rotate=_flag(values, "BOT_STATUS_ROTATE", False),
        pr_board_project_id=board_project_id,
        pr_board_owner=board_owner,
        pr_board_number=board_number,
        pr_board_sync_seconds=_bounded_int(values, "PR_BOARD_SYNC_SECONDS", 600, 60, 86400),
        pr_board_status_field=board_status_field,
        roles_daily_time="10:00" if role_settings is None else role_settings["roles_daily_time"],
        roles_backfill_on_boot=False if role_settings is None else role_settings["roles_backfill_on_boot"],
        support_agent_channel_ids=support_channels,
        support_agent_exclude_channel_ids=support_exclude_channels,
        support_agent_model=support_model,
        support_kb_refresh_hours=support_kb_refresh_hours,
        support_repro_enabled=support_repro_enabled,
        support_repro_backend=support_repro_backend,
        support_repro_sandbox_plan=support_repro_sandbox_plan,
        support_repro_timeout_seconds=support_repro_timeout_seconds,
        support_repro_max_runs=support_repro_max_runs,
        support_repro_memory_mb=support_repro_memory_mb,
        support_max_cost_usd=support_max_cost_usd,
        review_lifecycle_poll_seconds=review_lifecycle_poll_seconds,
        review_commit_poll_seconds=review_commit_poll_seconds,
        litellm_mirror_path=values.get("LITELLM_MIRROR_PATH", "").strip(),
        e2e_sandbox_enabled=e2e_sandbox_enabled,
        render_api_key=render_api_key,
        render_workspace_id=render_workspace_id,
        e2e_sandbox_plan=e2e_sandbox_plan,
        e2e_max_concurrent=e2e_max_concurrent,
        e2e_sandbox_timeout_seconds=e2e_sandbox_timeout_seconds,
        e2e_install_timeout_seconds=e2e_install_timeout_seconds,
        e2e_boot_timeout_seconds=e2e_boot_timeout_seconds,
        e2e_requests_timeout_seconds=e2e_requests_timeout_seconds,
        e2e_tests_timeout_seconds=e2e_tests_timeout_seconds,
        e2e_review_timeout_seconds=e2e_review_timeout_seconds,
        e2e_snapshot_name=e2e_snapshot_name,
        e2e_snapshot_time=e2e_snapshot_time,
        e2e_snapshot_ttl_seconds=e2e_snapshot_ttl_seconds,
        e2e_sweep_interval_seconds=e2e_sweep_interval_seconds,
        e2e_judge_model=e2e_judge_model,
        internal_api_token=internal_api_token,
        aria_eval_token=aria_eval_token,
        internal_api_port=internal_api_port,
        kg_enabled=kg_enabled,
        kg_db_path=kg_db_path,
        kg_refresh_hours=kg_refresh_hours,
        kg_branch=kg_branch,
        kg_build_mode=kg_build_mode,
        kg_manifest_url=kg_manifest_url,
        kg_artifact_url=kg_artifact_url,
        contributor_infer_threshold=contributor_infer_threshold,
        contributor_metrics_refresh_seconds=contributor_metrics_refresh_seconds,
        contributor_github_sync_seconds=contributor_github_sync_seconds,
        contributor_card_image_model=contributor_card_image_model,
        contributor_card_cache_dir=contributor_card_cache_dir,
        discord_verified_role_id=discord_verified_role_id,
        discord_unverified_role_id=discord_unverified_role_id,
        discord_verify_url=discord_verify_url,
        spam_moderation_enabled=spam_moderation_enabled,
        spam_moderation_max_warnings=spam_moderation_max_warnings,
        spam_moderation_model=spam_moderation_model,
        spam_moderation_min_confidence=spam_moderation_min_confidence,
    )


def _optional_discord_verify_url(values: dict[str, str]) -> str | None:
    """Resolve the public `/auth/discord/verify` URL from `DISCORD_VERIFY_URL` or `DISCORD_OAUTH_REDIRECT_URI`."""
    explicit = values.get("DISCORD_VERIFY_URL", "").strip()
    if explicit:
        return _https_url("DISCORD_VERIFY_URL", explicit, localhost_http=True)
    redirect_uri = values.get("DISCORD_OAUTH_REDIRECT_URI", "").strip()
    if not redirect_uri:
        return None
    validated = _https_url("DISCORD_OAUTH_REDIRECT_URI", redirect_uri, localhost_http=True)
    parts = urlsplit(validated)
    return f"{parts.scheme}://{parts.netloc}/auth/discord/verify"


def _pr_board_target(values: dict[str, str]) -> tuple[str | None, str | None, int | None]:
    project_id = values.get("PR_BOARD_PROJECT_ID", "").strip() or None
    owner = values.get("PR_BOARD_OWNER", "").strip() or None
    number_raw = values.get("PR_BOARD_NUMBER", "").strip()
    number: int | None = None
    if project_id is not None and not re.fullmatch(r"[A-Za-z0-9_=-]{4,120}", project_id):
        raise ValueError("PR_BOARD_PROJECT_ID must be a GitHub ProjectV2 node ID (e.g. PVT_...)")
    if owner is not None and not re.fullmatch(r"[A-Za-z0-9-]+", owner):
        raise ValueError("PR_BOARD_OWNER must be a GitHub organization or user login")
    if number_raw:
        if not re.fullmatch(r"[1-9][0-9]*", number_raw):
            raise ValueError("PR_BOARD_NUMBER must be a positive integer")
        number = int(number_raw)
        if number > 100000:
            raise ValueError("PR_BOARD_NUMBER must be between 1 and 100000")
    if project_id is None and bool(owner) != (number is not None):
        raise ValueError("PR_BOARD_OWNER and PR_BOARD_NUMBER must both be set (or set PR_BOARD_PROJECT_ID)")
    return project_id, owner, number


def _optional_cap(values: dict[str, str], name: str) -> int:
    """Unset, empty, or 0 means no cap. A positive integer is a limit."""
    raw = values.get(name)
    if raw is None or not str(raw).strip() or str(raw).strip() == "0":
        return 0
    text = str(raw).strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"{name} must be a non-negative integer")
    return int(text)


def _optional_timeout(values: dict[str, str], name: str, default: int) -> int:
    """Unset or empty uses ``default``. 0 means no wall-time cap."""
    raw = values.get(name)
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"{name} must be a non-negative integer")
    seconds = int(text)
    if seconds > 7200:
        raise ValueError(f"{name} must be between 0 and 7200")
    return seconds


def _optional_cost_usd(values: dict[str, str], name: str, default: float = 1.0) -> float:
    """Unset or empty uses ``default``. 0 disables the per-request USD budget cap."""
    raw = values.get(name)
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    try:
        amount = float(text)
    except ValueError as error:
        raise ValueError(f"{name} must be a non-negative number") from error
    if not math.isfinite(amount) or not 0.0 <= amount <= 100.0:
        raise ValueError(f"{name} must be between 0 and 100")
    return amount


DEFAULT_REVIEW_BASE_COST_USD = 1.0
DEFAULT_REVIEW_HARD_MAX_COST_USD = 4.0
ABSOLUTE_REVIEW_HARD_CAP_USD = 25.0


def _review_hard_max_cost_usd(
    values: dict[str, str],
    name: str = "REVIEW_HARD_MAX_COST_USD",
    default: float = DEFAULT_REVIEW_HARD_MAX_COST_USD,
) -> float:
    """Parse ``REVIEW_HARD_MAX_COST_USD`` strictly in ``(0, 25.0]`` (never unlimited)."""
    amount = _optional_cost_usd(values, name, default)
    if amount <= 0.0:
        logging.warning("%s=%s must be positive; using $%.2f hard cap", name, values.get(name, ""), default)
        return default
    if amount > ABSOLUTE_REVIEW_HARD_CAP_USD:
        logging.warning(
            "%s=%s clamped to $%.2f absolute per-review hard cap",
            name,
            values.get(name, ""),
            ABSOLUTE_REVIEW_HARD_CAP_USD,
        )
        return ABSOLUTE_REVIEW_HARD_CAP_USD
    return amount


def _review_cost_usd(
    values: dict[str, str],
    name: str = "REVIEW_MAX_COST_USD",
    default: float = DEFAULT_REVIEW_BASE_COST_USD,
    *,
    hard_cap: float | None = None,
) -> float:
    """Parse base review budget (``REVIEW_BASE_COST_USD`` or ``REVIEW_MAX_COST_USD``) in ``(0, hard_cap]``."""
    cap = float(hard_cap) if hard_cap is not None and hard_cap > 0 else DEFAULT_REVIEW_HARD_MAX_COST_USD
    effective_name = "REVIEW_BASE_COST_USD" if values.get("REVIEW_BASE_COST_USD", "").strip() else name
    amount = _optional_cost_usd(values, effective_name, default)
    if amount <= 0.0:
        logging.warning("%s=%s must be positive; using $%.2f base budget", effective_name, values.get(effective_name, ""), min(default, cap))
        return min(default, cap)
    if amount > cap:
        logging.warning("%s=%s clamped to $%.2f per-review hard cap", effective_name, values.get(effective_name, ""), cap)
        return cap
    return amount


def _bounded_int(values: dict[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = values.get(name, "").strip() or str(default)
    if not re.fullmatch(r"[0-9]+", raw):
        raise ValueError(f"{name} must be an integer")
    number = int(raw)
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def _bounded_float(values: dict[str, str], name: str, default: float, low: float, high: float) -> float:
    raw = values.get(name, "").strip()
    if not raw:
        return default
    try:
        number = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number between {low} and {high}") from error
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def _optional_discord_id(values: dict[str, str], name: str) -> str | None:
    raw = values.get(name, "").strip()
    if not raw:
        return None
    if not is_discord_id(raw):
        raise ValueError(f"{name} must be a Discord ID")
    return raw


def _optional_channel_ids(values: dict[str, str], name: str) -> tuple[str, ...]:
    raw = values.get(name, "").strip()
    if not raw:
        return ()
    channels = [part.strip() for part in raw.split(",") if part.strip()]
    if any(not is_discord_id(channel) for channel in channels):
        raise ValueError(f"{name} must be comma-separated Discord channel IDs")
    ordered: list[str] = []
    for channel in channels:
        if channel not in ordered:
            ordered.append(channel)
    return tuple(ordered)


def _logins(values: dict[str, str], name: str) -> tuple[str, ...]:
    raw = values.get(name, "").strip()
    if not raw:
        return ()
    logins = tuple(part.strip() for part in raw.split(",") if part.strip())
    if any(not re.fullmatch(r"[A-Za-z0-9-]+(?:\[bot\])?", login) for login in logins):
        raise ValueError(f"{name} must be comma-separated GitHub logins")
    return logins


def _weekday(values: dict[str, str]) -> int:
    from aria.engagement.weekly import parse_weekday
    return parse_weekday(values.get("MERGED_POST_WEEKDAY", "friday"))


def _clock(values: dict[str, str], name: str, default: str) -> str:
    text = values.get(name, "").strip() or default
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", text):
        raise ValueError(f"{name} must be HH:MM")
    return text


def _timezone(values: dict[str, str]) -> str:
    name = values.get("MERGED_POST_TIMEZONE", "").strip() or values.get("ROUNDUP_TIMEZONE", "").strip() or "America/Toronto"
    try:
        ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError("MERGED_POST_TIMEZONE must be an installed IANA timezone") from error
    return name


def _optional_iso_week(values: dict[str, str], name: str) -> str | None:
    raw = values.get(name, "").strip().upper()
    if not raw:
        return None
    match = re.fullmatch(r"([0-9]{4})-W(0[1-9]|[1-4][0-9]|5[0-3])", raw)
    if not match:
        raise ValueError(f"{name} must be an ISO week like 2026-W49")
    year, week = int(match.group(1)), int(match.group(2))
    try:
        datetime.fromisocalendar(year, week, 1)
    except ValueError as error:
        raise ValueError(f"{name} must be a valid ISO week like 2026-W49") from error
    return f"{year:04d}-W{week:02d}"


def _threshold(values: dict[str, str]) -> float:
    raw = values.get("DECISION_REPLY_THRESHOLD", "").strip() or "0.7"
    try:
        number = float(raw)
    except ValueError as error:
        raise ValueError("DECISION_REPLY_THRESHOLD must be between 0 and 1") from error
    if not 0 <= number <= 1:
        raise ValueError("DECISION_REPLY_THRESHOLD must be between 0 and 1")
    return number


def _trigger_comments(values: dict[str, str]):
    from aria.pr_review.triggers import parse_trigger_comments
    return parse_trigger_comments(values.get("REVIEW_TRIGGER_COMMENTS"))


def _ack_reactions(values: dict[str, str]) -> tuple[str, ...] | None:
    from aria.core.ack import parse_ack_reactions
    return parse_ack_reactions(values.get("ACK_REACTIONS"))


def _optional_flag(values: dict[str, str], name: str) -> bool | None:
    """Unset or empty means the caller picks. true and false are explicit."""
    raw = values.get(name)
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return value == "true"


def _flag(values: dict[str, str], name: str, default: bool) -> bool:
    raw = values.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return value == "true"


def _https_url(name: str, value: str, *, localhost_http: bool = False) -> str:
    parts = urlsplit(value)
    local = localhost_http and parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"}
    remote = parts.scheme == "https" and bool(parts.hostname)
    if (not local and not remote) or parts.username or parts.password or not parts.netloc:
        detail = "an https URL" if not localhost_http else "an https URL (http://localhost is allowed)"
        raise ValueError(f"{name} must be {detail}")
    return value


def _secret(name: str, values: dict[str, str], *, minimum: int = 8) -> str:
    value = values.get(name, "").strip()
    if len(value) < minimum or any(char.isspace() for char in value):
        raise ValueError(f"{name} must be at least {minimum} characters with no whitespace")
    return value


def _iso_timestamp(name: str, value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


def _discord_application(values: dict[str, str]) -> dict[str, str]:
    guild_id = values.get("DISCORD_GUILD_ID", "").strip()
    application_id = values.get("DISCORD_APPLICATION_ID", "").strip()
    if not is_discord_id(guild_id):
        raise ValueError("DISCORD_GUILD_ID must be a Discord guild ID")
    if not is_discord_id(application_id):
        raise ValueError("DISCORD_APPLICATION_ID must be a Discord application ID")
    public_key = values.get("DISCORD_PUBLIC_KEY", "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", public_key):
        raise ValueError("DISCORD_PUBLIC_KEY must be a 64-character hex Ed25519 public key")
    return {
        "discord_guild_id": guild_id,
        "discord_application_id": application_id,
        "discord_public_key": public_key,
    }


def _http_bind(values: dict[str, str]) -> tuple[str, int]:
    port_text = values.get("HTTP_PORT", "").strip() or values.get("PORT", "").strip() or "8080"
    try:
        port = int(port_text)
    except ValueError as error:
        raise ValueError("HTTP_PORT must be a TCP port") from error
    if not 1 <= port <= 65535:
        raise ValueError("HTTP_PORT must be a TCP port")
    host = values.get("HTTP_HOST", "").strip() or "0.0.0.0"
    if not re.fullmatch(r"[A-Za-z0-9._:-]{1,253}", host):
        raise ValueError("HTTP_HOST is not a valid bind address")
    return host, port


def _resolve_http_port_collision(values: dict[str, str], internal_api_port: int) -> int:
    """Keep the contributor HTTP server off the internal API port."""
    if values.get("HTTP_PORT", "").strip():
        raise ValueError("HTTP_PORT and INTERNAL_API_PORT must be different ports")
    fallback = 8080 if internal_api_port != 8080 else 8081
    logging.warning(
        "PORT=%s collides with INTERNAL_API_PORT; contributor HTTP server will listen on %s instead",
        internal_api_port,
        fallback,
    )
    return fallback


def _review_bots(values: dict[str, str]) -> tuple[str, ...]:
    raw = values.get("REVIEW_BOT_LOGINS", "").strip() or ",".join(_DEFAULT_REVIEW_BOTS)
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts or any(not re.fullmatch(r"[A-Za-z0-9-]+(?:\[bot\])?", part) for part in parts):
        raise ValueError("REVIEW_BOT_LOGINS must be comma-separated GitHub logins")
    ordered: list[str] = []
    for part in parts:
        login = part.lower()
        if login not in ordered:
            ordered.append(login)
    return tuple(ordered)


def _optional_model(values: dict[str, str], name: str) -> str:
    value = values.get(name, "").strip()
    if value and not re.fullmatch(r"[A-Za-z0-9_./:+-]{1,200}", value):
        raise ValueError(f"{name} must be a LiteLLM model name")
    return replace_retired_model(value, name)


def _review_settings(values: dict[str, str]) -> dict:
    app = _discord_application(values)
    host, port = _http_bind(values)
    raw_channels = values.get("REVIEW_CHANNEL_IDS", "").strip()
    if not raw_channels:
        raise ValueError("REVIEW_CHANNEL_IDS must list at least one Discord channel ID")
    channels = [part.strip() for part in raw_channels.split(",") if part.strip()]
    if not channels or any(not is_discord_id(channel) for channel in channels):
        raise ValueError("REVIEW_CHANNEL_IDS must be comma-separated Discord channel IDs")
    if len(set(channels)) != len(channels):
        raise ValueError("REVIEW_CHANNEL_IDS must be distinct")
    model = values.get("REVIEW_MODEL", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_./:+-]{1,200}", model):
        raise ValueError("REVIEW_MODEL must be a LiteLLM model name, like openai/gpt-4o-mini")
    model = replace_retired_model(model, "REVIEW_MODEL")
    strong_model = _optional_model(values, "REVIEW_STRONG_MODEL")
    standard_model = _optional_model(values, "REVIEW_STANDARD_MODEL")
    fallback_model = _optional_model(values, "REVIEW_FALLBACK_MODEL")
    role_id = values.get("REVIEW_MAINTAINER_ROLE_ID", "").strip()
    if role_id and not is_discord_id(role_id):
        raise ValueError("REVIEW_MAINTAINER_ROLE_ID must be a Discord role ID")
    cooldown_text = values.get("REVIEW_COOLDOWN_SECONDS", "").strip() or "600"
    if not re.fullmatch(r"[0-9]+", cooldown_text):
        raise ValueError("REVIEW_COOLDOWN_SECONDS must be a positive number of seconds")
    cooldown = int(cooldown_text)
    if not 30 <= cooldown <= 86400:
        raise ValueError("REVIEW_COOLDOWN_SECONDS must be between 30 and 86400")
    webhook_recheck = _flag(values, "REVIEW_WEBHOOK_RECHECK", False)
    classifier = values.get("REVIEW_CLASSIFIER_MODEL", "").strip() or "anthropic/claude-haiku-4-5"
    if not re.fullmatch(r"[A-Za-z0-9_./:+-]{1,200}", classifier):
        raise ValueError("REVIEW_CLASSIFIER_MODEL must be a LiteLLM model name")
    settings = {
        **app,
        "http_host": host,
        "http_port": port,
        "review_channel_ids": tuple(channels),
        "review_model": model,
        "review_strong_model": strong_model,
        "review_standard_model": standard_model,
        "review_fallback_model": fallback_model,
        "review_bot_logins": _review_bots(values),
        "review_maintainer_role_id": role_id or None,
        "review_cooldown_seconds": cooldown,
        "review_webhook_recheck": webhook_recheck,
        "review_require_ask": _flag(values, "REVIEW_REQUIRE_ASK", False),
        "review_classify": _flag(values, "REVIEW_CLASSIFY_MESSAGES", True),
        "review_watch_all_channels": _flag(values, "REVIEW_WATCH_ALL_CHANNELS", True),
        "review_max_steps": _optional_cap(values, "REVIEW_AGENT_MAX_STEPS"),
        "review_usage_cap": _optional_cap(values, "REVIEW_AGENT_MAX_TOKENS"),
        "review_hard_max_cost_usd": (hard_cap := _review_hard_max_cost_usd(values)),
        "review_max_cost_usd": _review_cost_usd(values, "REVIEW_MAX_COST_USD", 1.0, hard_cap=hard_cap),
        "review_cost_per_file_usd": _bounded_float(values, "REVIEW_COST_PER_FILE_USD", 0.06, 0.0, 2.0),
        "review_cost_per_100_lines_usd": _bounded_float(values, "REVIEW_COST_PER_100_LINES_USD", 0.05, 0.0, 2.0),
        "review_cost_per_subsystem_usd": _bounded_float(values, "REVIEW_COST_PER_SUBSYSTEM_USD", 0.10, 0.0, 2.0),
        "review_cost_risk_area_usd": _bounded_float(values, "REVIEW_COST_RISK_AREA_USD", 0.15, 0.0, 2.0),
        "review_timeout_seconds": _optional_timeout(values, "REVIEW_AGENT_TIMEOUT_SECONDS", 600),
        "review_daily_run_budget": _optional_cap(values, "REVIEW_DAILY_RUN_BUDGET"),
        "review_followup_cooldown_seconds": _bounded_int(values, "REVIEW_FOLLOWUP_COOLDOWN_SECONDS", 45, 10, 3600),
        "review_classifier_model": classifier,
        "review_agent_tracing": _optional_flag(values, "REVIEW_AGENT_TRACING"),
        "ack_reactions": _ack_reactions(values),
    }
    if webhook_recheck:
        settings["github_webhook_secret"] = _secret("GITHUB_WEBHOOK_SECRET", values, minimum=8)
    return settings


def _role_settings(values: dict[str, str]) -> dict:
    guild_id = values.get("DISCORD_GUILD_ID", "").strip()
    if not is_discord_id(guild_id):
        raise ValueError("DISCORD_GUILD_ID must be a Discord guild ID")
    application_id = _optional_discord_id(values, "DISCORD_APPLICATION_ID")
    raw_public_key = values.get("DISCORD_PUBLIC_KEY", "").strip().lower()
    if raw_public_key and not re.fullmatch(r"[0-9a-f]{64}", raw_public_key):
        raise ValueError("DISCORD_PUBLIC_KEY must be a 64-character hex Ed25519 public key")
    public_key = raw_public_key or None

    raw_oauth = (
        values.get("GITHUB_OAUTH_CLIENT_ID", "").strip(),
        values.get("GITHUB_OAUTH_CLIENT_SECRET", "").strip(),
        values.get("GITHUB_OAUTH_REDIRECT_URI", "").strip(),
    )
    if any(raw_oauth):
        oauth_client_id = _secret("GITHUB_OAUTH_CLIENT_ID", values, minimum=8)
        oauth_client_secret = _secret("GITHUB_OAUTH_CLIENT_SECRET", values, minimum=8)
        oauth_redirect_uri = _https_url(
            "GITHUB_OAUTH_REDIRECT_URI",
            raw_oauth[2],
            localhost_http=True,
        )
    else:
        oauth_client_id = None
        oauth_client_secret = None
        oauth_redirect_uri = None

    raw_webhook = values.get("GITHUB_WEBHOOK_SECRET", "").strip()
    webhook_secret = _secret("GITHUB_WEBHOOK_SECRET", values, minimum=8) if raw_webhook else None

    host, port = _http_bind(values)
    channel = values.get("ROLE_ANNOUNCEMENTS_CHANNEL_ID", "").strip()
    if channel and not is_discord_id(channel):
        raise ValueError("ROLE_ANNOUNCEMENTS_CHANNEL_ID must be a Discord channel ID")
    invites = _flag(values, "PR_COMMENT_INVITES_ENABLED", False)
    invite_url = values.get("DISCORD_INVITE_URL", "").strip()
    if invites:
        if not invite_url:
            raise ValueError("DISCORD_INVITE_URL is required when PR_COMMENT_INVITES_ENABLED=true")
        invite_url = _https_url("DISCORD_INVITE_URL", invite_url)
    elif invite_url:
        invite_url = _https_url("DISCORD_INVITE_URL", invite_url)
    role_ids = {}
    role_names = dict(DEFAULT_ROLE_NAMES)
    for key in ROLE_KEYS:
        role_id = values.get(ROLE_ID_ENV[key], "").strip()
        if not is_discord_id(role_id):
            raise ValueError(f"{ROLE_ID_ENV[key]} must be a Discord role ID")
        role_ids[key] = role_id
        custom = values.get(ROLE_NAME_ENV[key], "").strip()
        if custom:
            if len(custom) > 100 or any(char in custom for char in "\r\n@"):
                raise ValueError(f"{ROLE_NAME_ENV[key]} must be a single-line role name")
            role_names[key] = custom
    if len(set(role_ids.values())) != len(role_ids):
        raise ValueError("Contributor role IDs must be distinct")
    db_path = values.get("ROLES_DB_PATH", "").strip() or ".data/contributor_roles.db"
    if db_path == ":memory:" or "\x00" in db_path:
        raise ValueError("ROLES_DB_PATH must be a file path")
    return {
        "discord_guild_id": guild_id,
        "discord_application_id": application_id,
        "discord_public_key": public_key,
        "github_oauth_client_id": oauth_client_id,
        "github_oauth_client_secret": oauth_client_secret,
        "github_webhook_secret": webhook_secret,
        "github_oauth_redirect_uri": oauth_redirect_uri,
        "role_announcements_channel_id": channel or None,
        "roles_announce_enabled": _flag(values, "ROLES_ANNOUNCE_ENABLED", False),
        "discord_invite_url": invite_url or None,
        "pr_comment_invites_enabled": invites,
        "merge_shoutouts_enabled": _flag(values, "MERGE_SHOUTOUTS_ENABLED", True),
        "http_host": host,
        "http_port": port,
        "role_ids": role_ids,
        "role_names": role_names,
        "backfill_since": _iso_timestamp(
            "BACKFILL_SINCE",
            values.get("BACKFILL_SINCE", "").strip() or "2023-01-01T00:00:00+00:00",
        ),
        "roles_daily_time": _clock(values, "ROLES_DAILY_TIME", "10:00"),
        "roles_backfill_on_boot": _flag(values, "ROLES_BACKFILL_ON_BOOT", False),
    }
