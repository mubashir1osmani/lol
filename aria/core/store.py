"""SQLite persistence for GitHub links, merged PRs, and granted roles.

The weekly thank-you ledger stays in the JSON state file. This database is
separate so role history cannot reset announcement dedupe.

The SQL is ordinary (explicit columns, no SQLite-only types) so a Postgres
backend can replace this module later: keep the method names, switch
placeholders from ``?`` to ``%s``, and translate ``INSERT OR IGNORE`` to
``INSERT ... ON CONFLICT DO NOTHING``. Callers only use these methods.
"""

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

from aria.core.config import is_discord_id
from aria.core.schedule import UTC, iso, parse_time

_LOGIN = re.compile(r"[A-Za-z0-9-]+(?:\[bot\])?")
_INVITE_PENDING = "pending"
_TODO_UNSET = object()
VALID_TODO_STAGES = ("to_test", "testing", "ready_for_maintainer", "done")
TODO_CARD_NOTES_MAX_CHARS = 1000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS github_links (
    discord_id TEXT PRIMARY KEY,
    github_login TEXT NOT NULL,
    github_user_id INTEGER NOT NULL UNIQUE,
    linked_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS github_links_login_lower
    ON github_links (lower(github_login));

CREATE TABLE IF NOT EXISTS merged_pull_requests (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    github_user_id INTEGER NOT NULL,
    github_login TEXT NOT NULL,
    merged_at TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    labels_json TEXT NOT NULL,
    files_json TEXT NOT NULL,
    shoutout_at TEXT,
    invite_commented_at TEXT,
    is_coauthor INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (repository, number)
);
CREATE INDEX IF NOT EXISTS merged_pull_requests_author
    ON merged_pull_requests (repository, github_user_id);
CREATE INDEX IF NOT EXISTS merged_pull_requests_login
    ON merged_pull_requests (repository, lower(github_login));

CREATE TABLE IF NOT EXISTS pull_request_coauthors (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    github_login_lower TEXT NOT NULL,
    github_login TEXT NOT NULL,
    github_user_id INTEGER NOT NULL DEFAULT 0,
    merged_at TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    labels_json TEXT NOT NULL DEFAULT '[]',
    files_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (repository, number, github_login_lower)
);
CREATE INDEX IF NOT EXISTS pull_request_coauthors_login
    ON pull_request_coauthors (repository, github_login_lower);
CREATE INDEX IF NOT EXISTS pull_request_coauthors_user
    ON pull_request_coauthors (repository, github_user_id);

CREATE TABLE IF NOT EXISTS role_grants (
    discord_id TEXT NOT NULL,
    role_key TEXT NOT NULL,
    role_name TEXT NOT NULL,
    granted_at TEXT NOT NULL,
    announced_at TEXT,
    PRIMARY KEY (discord_id, role_key)
);

CREATE TABLE IF NOT EXISTS weekly_role_callouts (
    repository TEXT NOT NULL,
    discord_id TEXT NOT NULL,
    role_key TEXT NOT NULL,
    week_key TEXT NOT NULL,
    announced_at TEXT NOT NULL,
    PRIMARY KEY (repository, discord_id, role_key)
);

CREATE TABLE IF NOT EXISTS oauth_states (
    state TEXT PRIMARY KEY,
    discord_id TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backfill_windows (
    repository TEXT NOT NULL,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    PRIMARY KEY (repository, window_start, window_end)
);

CREATE TABLE IF NOT EXISTS backfill_window_progress (
    repository TEXT NOT NULL,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (repository, window_start, window_end)
);

CREATE TABLE IF NOT EXISTS contributor_role_snapshots (
    repository TEXT NOT NULL,
    github_login_lower TEXT NOT NULL,
    github_login TEXT NOT NULL,
    github_user_id INTEGER NOT NULL DEFAULT 0,
    authored_prs INTEGER NOT NULL DEFAULT 0,
    coauthor_credits INTEGER NOT NULL DEFAULT 0,
    total_prs INTEGER NOT NULL DEFAULT 0,
    max_prs_in_month INTEGER NOT NULL DEFAULT 0,
    roles_json TEXT NOT NULL DEFAULT '[]',
    in_discord INTEGER NOT NULL DEFAULT 0,
    discord_id TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (repository, github_login_lower)
);
CREATE INDEX IF NOT EXISTS contributor_role_snapshots_repo_total
    ON contributor_role_snapshots (repository, total_prs DESC, authored_prs DESC);

CREATE TABLE IF NOT EXISTS review_threads (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    channel_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_reviewed_at TEXT,
    last_followup_at TEXT,
    head_sha TEXT,
    merged_at TEXT,
    merge_commit_sha TEXT,
    merge_notified_at TEXT,
    release_url TEXT,
    release_tag TEXT,
    release_notified_at TEXT,
    closed_unmerged_at TEXT,
    lifecycle_skipped_at TEXT,
    raised_issues_json TEXT,
    last_verdict TEXT,
    rechecked_sha TEXT,
    PRIMARY KEY (repository, number)
);
CREATE INDEX IF NOT EXISTS review_threads_thread_id
    ON review_threads (thread_id);
CREATE INDEX IF NOT EXISTS review_threads_message
    ON review_threads (channel_id, message_id);

CREATE TABLE IF NOT EXISTS review_requests (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    channel_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    status TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'new',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    PRIMARY KEY (repository, number, message_id)
);
CREATE INDEX IF NOT EXISTS review_requests_lookup
    ON review_requests (repository, status, updated_at);

CREATE TABLE IF NOT EXISTS review_cursors (
    channel_id TEXT PRIMARY KEY,
    last_message_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_budget (
    day TEXT PRIMARY KEY,
    runs INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS review_triggers (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    head_sha TEXT NOT NULL,
    body TEXT NOT NULL,
    posted_at TEXT NOT NULL,
    PRIMARY KEY (repository, number, head_sha, body)
);

CREATE TABLE IF NOT EXISTS merged_weeks (
    repository TEXT NOT NULL,
    week_key TEXT NOT NULL,
    posted_at TEXT NOT NULL,
    via TEXT NOT NULL DEFAULT 'scheduler',
    PRIMARY KEY (repository, week_key)
);

CREATE TABLE IF NOT EXISTS github_discord_matches (
    github_login TEXT PRIMARY KEY,
    github_user_id INTEGER,
    discord_id TEXT NOT NULL,
    method TEXT NOT NULL,
    confidence REAL NOT NULL,
    matched_at TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS match_rejections (
    github_login TEXT NOT NULL,
    discord_id TEXT NOT NULL,
    rejected_at TEXT NOT NULL,
    rejected_by TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (github_login, discord_id)
);
CREATE INDEX IF NOT EXISTS match_rejections_discord
    ON match_rejections (discord_id);

CREATE TABLE IF NOT EXISTS github_users_cache (
    github_login TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    blog TEXT NOT NULL DEFAULT '',
    twitter_username TEXT NOT NULL DEFAULT '',
    bio TEXT NOT NULL DEFAULT '',
    email_local TEXT NOT NULL DEFAULT '',
    commit_name TEXT NOT NULL DEFAULT '',
    profile_json TEXT NOT NULL DEFAULT '',
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pr_link_posters (
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    discord_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    message_text TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    channel_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (repo, pr_number, message_id)
);
CREATE INDEX IF NOT EXISTS pr_link_posters_repo_pr
    ON pr_link_posters (repo, pr_number);

CREATE TABLE IF NOT EXISTS match_attempts (
    login TEXT PRIMARY KEY,
    attempted_at TEXT NOT NULL,
    signature TEXT NOT NULL,
    outcome TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pr_board_items (
    project_id TEXT NOT NULL,
    repository TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    pr_node_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT '',
    pr_updated_at TEXT NOT NULL DEFAULT '',
    synced_at TEXT NOT NULL,
    PRIMARY KEY (project_id, repository, pr_number)
);

CREATE TABLE IF NOT EXISTS pr_board_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roles_poller_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS author_merged_counts (
    repository TEXT NOT NULL,
    github_login TEXT NOT NULL,
    github_user_id INTEGER,
    total_count INTEGER NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (repository, github_login)
);

CREATE TABLE IF NOT EXISTS roles_daily_runs (
    repository TEXT NOT NULL,
    run_date TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    via TEXT NOT NULL DEFAULT 'scheduler',
    prs_discovered INTEGER NOT NULL DEFAULT 0,
    roles_granted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (repository, run_date)
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    name TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_locks (
    lock_name TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS member_identity_notes (
    discord_id TEXT PRIMARY KEY,
    inferred_github_login TEXT,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    message_links_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.0,
    last_message_id TEXT NOT NULL DEFAULT '',
    last_seen_message_id TEXT NOT NULL DEFAULT '',
    messages_scanned INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_member_identity_notes_login
    ON member_identity_notes(lower(inferred_github_login));

CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    content TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kb_documents_source
    ON kb_documents(source);

CREATE TABLE IF NOT EXISTS kb_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS support_replies (
    message_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL,
    action TEXT NOT NULL,
    posted_message_id TEXT NOT NULL DEFAULT '',
    replied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback_queue (
    dedupe_key TEXT PRIMARY KEY,
    pr_number INTEGER NOT NULL,
    kind TEXT NOT NULL,
    case_json TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    maintainer TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS review_findings_log (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    head_sha TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL DEFAULT '',
    issues_json TEXT NOT NULL DEFAULT '[]',
    reviewed_at TEXT NOT NULL,
    PRIMARY KEY (repository, number, reviewed_at)
);

CREATE TABLE IF NOT EXISTS review_outcomes (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    outcome TEXT NOT NULL DEFAULT '',
    label TEXT NOT NULL DEFAULT '',
    case_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'watching',
    next_check_at TEXT NOT NULL DEFAULT '',
    checked_at TEXT NOT NULL DEFAULT '',
    labelled_at TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (repository, number)
);

CREATE TABLE IF NOT EXISTS feedback_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS e2e_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pr_claims (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    claimed_by TEXT NOT NULL,
    claimed_at TEXT NOT NULL,
    PRIMARY KEY (repository, number)
);

CREATE TABLE IF NOT EXISTS pr_todo_cards (
    repository TEXT NOT NULL,
    number INTEGER NOT NULL,
    stage TEXT NOT NULL DEFAULT '',
    maintainer TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    added_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (repository, number)
);
CREATE INDEX IF NOT EXISTS pr_todo_cards_repo_updated
    ON pr_todo_cards (repository, updated_at DESC);

CREATE TABLE IF NOT EXISTS eval_idempotency (
    idempotency_key TEXT PRIMARY KEY,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS eval_idempotency_created_at
    ON eval_idempotency (created_at);

CREATE TABLE IF NOT EXISTS lessons (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    path_glob TEXT NOT NULL DEFAULT '',
    rule TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    source_pr TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'candidate',
    created_at TEXT NOT NULL,
    promoted_at TEXT NOT NULL DEFAULT '',
    eval_baseline TEXT NOT NULL DEFAULT '',
    eval_candidate TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 1,
    retired_at TEXT NOT NULL DEFAULT '',
    retired_reason TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_lessons_status_scope
    ON lessons (status, scope, promoted_at DESC, created_at DESC);

CREATE TABLE IF NOT EXISTS insights_daily (
    guild_id TEXT NOT NULL,
    day TEXT NOT NULL,
    joins INTEGER NOT NULL DEFAULT 0,
    leaves INTEGER NOT NULL DEFAULT 0,
    member_count INTEGER,
    messages INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (guild_id, day)
);

CREATE TABLE IF NOT EXISTS insights_channel_daily (
    guild_id TEXT NOT NULL,
    day TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    messages INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, day, channel_id)
);
CREATE INDEX IF NOT EXISTS insights_channel_daily_guild_day
    ON insights_channel_daily (guild_id, day);

CREATE TABLE IF NOT EXISTS insights_channels (
    guild_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    channel_name TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (guild_id, channel_id)
);

CREATE TABLE IF NOT EXISTS insights_active_members (
    guild_id TEXT NOT NULL,
    day TEXT NOT NULL,
    member_hash TEXT NOT NULL,
    PRIMARY KEY (guild_id, day, member_hash)
);
CREATE INDEX IF NOT EXISTS insights_active_members_guild_day
    ON insights_active_members (guild_id, day);

CREATE TABLE IF NOT EXISTS insights_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contributors (
    contributor_key TEXT PRIMARY KEY,
    discord_user_id TEXT UNIQUE,
    discord_username TEXT NOT NULL DEFAULT '',
    discord_display_name TEXT NOT NULL DEFAULT '',
    discord_left_server INTEGER NOT NULL DEFAULT 0,
    github_login TEXT,
    github_id INTEGER UNIQUE,
    mapping_source TEXT NOT NULL DEFAULT 'unmapped',
    confidence REAL NOT NULL DEFAULT 0.0,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    is_maintainer_or_staff INTEGER NOT NULL DEFAULT 0,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_contributors_github_login_lower
    ON contributors (lower(github_login))
    WHERE github_login IS NOT NULL AND github_login != '';
CREATE INDEX IF NOT EXISTS idx_contributors_mapping_source
    ON contributors (mapping_source, confidence DESC);

CREATE TABLE IF NOT EXISTS contributor_candidates (
    discord_user_id TEXT NOT NULL,
    github_login_lower TEXT NOT NULL,
    github_login TEXT NOT NULL,
    github_id INTEGER,
    score REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'pending',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    discord_username TEXT NOT NULL DEFAULT '',
    discord_display_name TEXT NOT NULL DEFAULT '',
    discord_left_server INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (discord_user_id, github_login_lower)
);
CREATE INDEX IF NOT EXISTS idx_contributor_candidates_status_score
    ON contributor_candidates (status, score DESC, updated_at DESC);

CREATE TABLE IF NOT EXISTS contributor_metrics (
    contributor_key TEXT NOT NULL,
    repository TEXT NOT NULL,
    merged_prs INTEGER NOT NULL DEFAULT 0,
    open_prs INTEGER NOT NULL DEFAULT 0,
    closed_unmerged_prs INTEGER NOT NULL DEFAULT 0,
    issues_opened INTEGER NOT NULL DEFAULT 0,
    reviews_comments INTEGER NOT NULL DEFAULT 0,
    first_contribution_at TEXT NOT NULL DEFAULT '',
    last_contribution_at TEXT NOT NULL DEFAULT '',
    contributions_30d INTEGER NOT NULL DEFAULT 0,
    contributions_90d INTEGER NOT NULL DEFAULT 0,
    discord_messages_30d INTEGER NOT NULL DEFAULT 0,
    discord_messages_90d INTEGER NOT NULL DEFAULT 0,
    discord_active_days_30d INTEGER NOT NULL DEFAULT 0,
    discord_active_days_90d INTEGER NOT NULL DEFAULT 0,
    aria_reviewed_prs INTEGER NOT NULL DEFAULT 0,
    coauthored_prs INTEGER NOT NULL DEFAULT 0,
    merge_rate REAL NOT NULL DEFAULT 0.0,
    earned_roles_json TEXT NOT NULL DEFAULT '[]',
    activity_tier TEXT NOT NULL DEFAULT 'new',
    refreshed_at TEXT NOT NULL,
    PRIMARY KEY (contributor_key, repository)
);
CREATE INDEX IF NOT EXISTS idx_contributor_metrics_repo_tier
    ON contributor_metrics (repository, activity_tier, merged_prs DESC);

CREATE TABLE IF NOT EXISTS contributor_discord_daily (
    guild_id TEXT NOT NULL,
    discord_user_id TEXT NOT NULL,
    day TEXT NOT NULL,
    messages INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, discord_user_id, day)
);
CREATE INDEX IF NOT EXISTS idx_contributor_discord_daily_user_day
    ON contributor_discord_daily (discord_user_id, day);

CREATE TABLE IF NOT EXISTS github_entity_cache (
    cache_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contributor_prs (
    repository TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    contributor_key TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'author',
    title TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL DEFAULT '',
    merged_at TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (repository, pr_number, contributor_key, role)
);
CREATE INDEX IF NOT EXISTS idx_contributor_prs_repo_key
    ON contributor_prs (repository, contributor_key, merged_at DESC, created_at DESC, pr_number DESC);

CREATE TABLE IF NOT EXISTS contributor_github_events (
    repository TEXT NOT NULL,
    event_type TEXT NOT NULL,
    item_key TEXT NOT NULL,
    contributor_key TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (repository, event_type, item_key, contributor_key)
);
CREATE INDEX IF NOT EXISTS idx_contributor_gh_events_repo_key
    ON contributor_github_events (repository, contributor_key, event_type, created_at DESC);

CREATE TABLE IF NOT EXISTS crawl_state (
    crawl_key TEXT PRIMARY KEY,
    repository TEXT NOT NULL,
    phase TEXT NOT NULL DEFAULT 'idle',
    cursor TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    items_processed INTEGER NOT NULL DEFAULT 0,
    last_synced_at TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS release_watches (
    repository TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    thread_id TEXT NOT NULL,
    requester_id TEXT NOT NULL DEFAULT '',
    merge_commit_sha TEXT NOT NULL DEFAULT '',
    merged_at TEXT,
    created_at TEXT NOT NULL,
    notified_tag TEXT,
    notified_at TEXT,
    PRIMARY KEY (repository, pr_number, thread_id)
);
CREATE INDEX IF NOT EXISTS release_watches_pending
    ON release_watches (repository, notified_at, created_at);

CREATE TABLE IF NOT EXISTS release_tag_prs (
    repository TEXT NOT NULL,
    tag_name TEXT NOT NULL,
    prev_tag_name TEXT NOT NULL DEFAULT '',
    pr_numbers_json TEXT NOT NULL DEFAULT '[]',
    computed_at TEXT NOT NULL,
    PRIMARY KEY (repository, tag_name)
);

CREATE TABLE IF NOT EXISTS verified_members (
    discord_user_id TEXT PRIMARY KEY,
    discord_username TEXT NOT NULL DEFAULT '',
    discord_global_name TEXT NOT NULL DEFAULT '',
    email TEXT NOT NULL,
    email_verified INTEGER NOT NULL DEFAULT 0,
    guild_id TEXT NOT NULL DEFAULT '',
    role_assigned_at TEXT,
    verified_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_verified_members_verified_at
    ON verified_members (verified_at DESC);
CREATE INDEX IF NOT EXISTS idx_verified_members_email
    ON verified_members (lower(email));

CREATE TABLE IF NOT EXISTS verification_funnel_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    discord_user_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    unverified_assigned INTEGER NOT NULL DEFAULT 0,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vfe_created_at
    ON verification_funnel_events (created_at);
CREATE INDEX IF NOT EXISTS idx_vfe_guild_type_created
    ON verification_funnel_events (guild_id, event_type, created_at);
CREATE INDEX IF NOT EXISTS idx_vfe_guild_user_type
    ON verification_funnel_events (guild_id, discord_user_id, event_type, created_at);

CREATE TABLE IF NOT EXISTS verification_join_state (
    guild_id TEXT NOT NULL,
    discord_user_id TEXT NOT NULL,
    first_joined_at TEXT NOT NULL,
    last_joined_at TEXT NOT NULL,
    join_count INTEGER NOT NULL DEFAULT 1,
    unverified_assigned INTEGER NOT NULL DEFAULT 0,
    verified_at TEXT,
    left_unverified_at TEXT,
    status TEXT NOT NULL DEFAULT 'unverified',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (guild_id, discord_user_id)
);
CREATE INDEX IF NOT EXISTS idx_vjs_guild_status
    ON verification_join_state (guild_id, status);
CREATE INDEX IF NOT EXISTS idx_vjs_guild_last_joined
    ON verification_join_state (guild_id, last_joined_at);

CREATE TABLE IF NOT EXISTS spam_strikes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    category TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    action_taken TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spam_strikes_guild_user
    ON spam_strikes (guild_id, user_id, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_spam_strikes_message
    ON spam_strikes (guild_id, message_id);
"""


def _strings(value: object) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("Expected a list of strings")
    return list(value)


class Store:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            parent = Path(path).parent
            if parent == Path("/"):
                raise ValueError("ROLES_DB_PATH must not live in the filesystem root")
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=30000")
        if path != ":memory:":
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass
        with self._lock:
            self._conn.executescript(_SCHEMA)
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(review_threads)")}
            if columns and "last_followup_at" not in columns:
                self._conn.execute("ALTER TABLE review_threads ADD COLUMN last_followup_at TEXT")
            self._migrate_review_threads_drop_unique_thread_id()
            rt_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(review_threads)")}
            for col in (
                "merged_at",
                "merge_commit_sha",
                "merge_notified_at",
                "release_url",
                "release_tag",
                "release_notified_at",
                "closed_unmerged_at",
                "lifecycle_skipped_at",
                "raised_issues_json",
                "last_verdict",
                "rechecked_sha",
            ):
                if rt_columns and col not in rt_columns:
                    self._conn.execute(f"ALTER TABLE review_threads ADD COLUMN {col} TEXT")
            mw_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(merged_weeks)")}
            if mw_columns and "via" not in mw_columns:
                self._conn.execute("ALTER TABLE merged_weeks ADD COLUMN via TEXT NOT NULL DEFAULT 'scheduler'")
            guc_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(github_users_cache)")}
            if guc_columns and "commit_name" not in guc_columns:
                self._conn.execute("ALTER TABLE github_users_cache ADD COLUMN commit_name TEXT NOT NULL DEFAULT ''")
            if guc_columns and "profile_json" not in guc_columns:
                self._conn.execute("ALTER TABLE github_users_cache ADD COLUMN profile_json TEXT NOT NULL DEFAULT ''")
            plp_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(pr_link_posters)")}
            if plp_columns and "message_text" not in plp_columns:
                self._conn.execute("ALTER TABLE pr_link_posters ADD COLUMN message_text TEXT NOT NULL DEFAULT ''")
            if plp_columns and "source" not in plp_columns:
                self._conn.execute("ALTER TABLE pr_link_posters ADD COLUMN source TEXT NOT NULL DEFAULT ''")
            if plp_columns and "channel_id" not in plp_columns:
                self._conn.execute("ALTER TABLE pr_link_posters ADD COLUMN channel_id TEXT NOT NULL DEFAULT ''")
            gdm_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(github_discord_matches)")}
            if gdm_columns and "evidence" not in gdm_columns:
                self._conn.execute("ALTER TABLE github_discord_matches ADD COLUMN evidence TEXT NOT NULL DEFAULT ''")
            mpr_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(merged_pull_requests)")}
            if mpr_columns and "is_coauthor" not in mpr_columns:
                self._conn.execute(
                    "ALTER TABLE merged_pull_requests ADD COLUMN is_coauthor INTEGER NOT NULL DEFAULT 0"
                )
            vfe_columns = {
                row[1] for row in self._conn.execute("PRAGMA table_info(verification_funnel_events)")
            }
            if vfe_columns and "session_id" not in vfe_columns:
                self._conn.execute(
                    "ALTER TABLE verification_funnel_events "
                    "ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vfe_session_id "
                "ON verification_funnel_events (guild_id, session_id)"
            )
            # One-time migration for the bogus 2026-W48 mark created by an ephemeral /merged-this-week preview.
            # Guarded by schema_migrations so it runs at most once and never touches legitimate public posts.
            migration_name = "clear_bogus_2026_w48_preview_v1"
            already_migrated = self._conn.execute(
                "SELECT 1 FROM schema_migrations WHERE name = ?",
                (migration_name,),
            ).fetchone()
            if already_migrated is None:
                bad_rows = self._conn.execute(
                    "SELECT repository, week_key, posted_at, via FROM merged_weeks "
                    "WHERE week_key = '2026-W48' "
                    "AND (posted_at LIKE '2026-11-27T20:34:06%' OR via IN ('preview', 'manual_preview'))",
                ).fetchall()
                if bad_rows:
                    self._conn.execute(
                        "DELETE FROM merged_weeks "
                        "WHERE week_key = '2026-W48' "
                        "AND (posted_at LIKE '2026-11-27T20:34:06%' OR via IN ('preview', 'manual_preview'))",
                    )
                    for row in bad_rows:
                        logging.info(
                            "Cleared bogus ephemeral-preview merged_weeks entry for %s %s "
                            "(posted_at=%s, via=%s) so scheduled post can run",
                            row["repository"],
                            row["week_key"],
                            row["posted_at"],
                            row["via"],
                        )
                self._conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (name, applied_at) VALUES (?, datetime('now'))",
                    (migration_name,),
                )
            contrib_cols = {row[1] for row in self._conn.execute("PRAGMA table_info(contributors)")}
            if "discord_left_server" not in contrib_cols:
                self._conn.execute("ALTER TABLE contributors ADD COLUMN discord_left_server INTEGER NOT NULL DEFAULT 0")
            if "is_maintainer_or_staff" not in contrib_cols:
                self._conn.execute("ALTER TABLE contributors ADD COLUMN is_maintainer_or_staff INTEGER NOT NULL DEFAULT 0")
            cand_cols = {row[1] for row in self._conn.execute("PRAGMA table_info(contributor_candidates)")}
            if "discord_left_server" not in cand_cols:
                self._conn.execute(
                    "ALTER TABLE contributor_candidates ADD COLUMN discord_left_server INTEGER NOT NULL DEFAULT 0"
                )
            self._migrate_contributors_identity_v1()
            self._migrate_contributors_identity_repair_v2()
            self._migrate_contributors_repair_v3()
            self._migrate_contributors_repair_v4_staff_weak()
            self._migrate_contributors_part2_seed_prs_v1()
            self._conn.commit()
        if path != ":memory:":
            os.chmod(path, 0o600)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def link_account(self, discord_id: str, github_login: str, github_user_id: int, linked_at: str) -> str | None:
        """Link the accounts. Return an error message, or None on success.

        Linking the same pair again refreshes the GitHub login. A Discord
        account cannot hold two GitHub accounts, and a GitHub account cannot
        be claimed by a second Discord account.
        """
        if not is_discord_id(discord_id) or not _LOGIN.fullmatch(github_login):
            raise ValueError("Invalid Discord id or GitHub login")
        if not isinstance(github_user_id, int) or github_user_id <= 0:
            raise ValueError("Invalid GitHub user id")
        with self._lock:
            by_discord = self._conn.execute(
                "SELECT github_login, github_user_id FROM github_links WHERE discord_id = ?",
                (discord_id,),
            ).fetchone()
            by_github = self._conn.execute(
                "SELECT discord_id, github_login FROM github_links WHERE github_user_id = ?",
                (github_user_id,),
            ).fetchone()
            if by_discord and int(by_discord["github_user_id"]) != github_user_id:
                return f"your discord account is already linked to {by_discord['github_login']}. use /unlink-github first."
            if by_github and by_github["discord_id"] != discord_id:
                return "that github account is already linked to another discord user."
            try:
                if by_discord:
                    self._conn.execute(
                        "UPDATE github_links SET github_login = ?, linked_at = ? WHERE discord_id = ?",
                        (github_login, linked_at, discord_id),
                    )
                else:
                    self._conn.execute(
                        "INSERT INTO github_links (discord_id, github_login, github_user_id, linked_at) VALUES (?, ?, ?, ?)",
                        (discord_id, github_login, github_user_id, linked_at),
                    )
                self._upsert_contributor_locked(
                    discord_user_id=discord_id,
                    github_login=github_login,
                    github_id=github_user_id,
                    mapping_source="verified_oauth",
                    confidence=1.0,
                    evidence=[{"signal": "verified_oauth", "score": 1.0, "github_login": github_login, "github_id": github_user_id}],
                    seen_at=linked_at,
                    updated_at=linked_at,
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                self._conn.rollback()
                return "that github account is already linked to another discord user."
        return None

    def unlink(self, discord_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM github_links WHERE discord_id = ?", (discord_id,))
            if cursor.rowcount == 1:
                now_ts = iso(datetime.now(UTC))
                self._conn.execute(
                    """
                    UPDATE contributors
                    SET github_login = NULL,
                        github_id = NULL,
                        mapping_source = 'unmapped',
                        confidence = 0.0,
                        evidence_json = '[]',
                        updated_at = ?
                    WHERE discord_user_id = ? AND mapping_source = 'verified_oauth'
                    """,
                    (now_ts, discord_id),
                )
            self._conn.commit()
            return cursor.rowcount == 1

    def link_for_discord(self, discord_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT discord_id, github_login, github_user_id, linked_at FROM github_links WHERE discord_id = ?",
                (discord_id,),
            ).fetchone()
        return dict(row) if row else None

    def link_for_github_user(self, github_user_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT discord_id, github_login, github_user_id, linked_at FROM github_links WHERE github_user_id = ?",
                (github_user_id,),
            ).fetchone()
        return dict(row) if row else None

    def all_links(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT discord_id, github_login, github_user_id, linked_at FROM github_links ORDER BY linked_at"
            ).fetchall()
        return [dict(row) for row in rows]

    def put_oauth_state(self, state: str, discord_id: str, expires_at: str, now: str) -> None:
        if not is_discord_id(discord_id) or not re.fullmatch(r"[A-Za-z0-9_-]{20,200}", state):
            raise ValueError("Invalid OAuth state")
        with self._lock:
            self._conn.execute("DELETE FROM oauth_states WHERE expires_at <= ?", (now,))
            self._conn.execute(
                """
                INSERT INTO oauth_states (state, discord_id, expires_at) VALUES (?, ?, ?)
                ON CONFLICT(state) DO UPDATE SET
                    discord_id = excluded.discord_id,
                    expires_at = excluded.expires_at
                """,
                (state, discord_id, expires_at),
            )
            self._conn.commit()

    def pop_oauth_state(self, state: str, now: str) -> str | None:
        """Return the Discord id and delete the state. Expired states return None."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{20,200}", state):
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT discord_id, expires_at FROM oauth_states WHERE state = ?",
                (state,),
            ).fetchone()
            self._conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
            self._conn.commit()
        if row is None or row["expires_at"] <= now:
            return None
        return row["discord_id"]

    def upsert_pull(
        self,
        *,
        repository: str,
        number: int,
        github_user_id: int,
        github_login: str,
        merged_at: str,
        title: str,
        labels: list[str],
        files: list[str],
        is_coauthor: bool = False,
    ) -> None:
        if not _LOGIN.fullmatch(github_login):
            raise ValueError("Invalid GitHub login")
        labels = _strings(labels)
        files = _strings(files)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO merged_pull_requests (
                    repository, number, github_user_id, github_login, merged_at, title, labels_json, files_json, is_coauthor
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, number) DO UPDATE SET
                    github_user_id = excluded.github_user_id,
                    github_login = excluded.github_login,
                    merged_at = excluded.merged_at,
                    title = excluded.title,
                    labels_json = excluded.labels_json,
                    files_json = CASE
                        WHEN excluded.files_json = '[]' AND merged_pull_requests.files_json != '[]'
                        THEN merged_pull_requests.files_json
                        ELSE excluded.files_json
                    END,
                    is_coauthor = excluded.is_coauthor
                """,
                (
                    repository,
                    number,
                    github_user_id,
                    github_login,
                    merged_at,
                    title[:300],
                    json.dumps(labels),
                    json.dumps(files),
                    1 if is_coauthor else 0,
                ),
            )
            self._conn.commit()

    def upsert_pull_coauthor(
        self,
        *,
        repository: str,
        number: int,
        github_login: str,
        merged_at: str,
        github_user_id: int = 0,
        title: str = "",
        labels: list[str] | None = None,
        files: list[str] | None = None,
    ) -> None:
        """Persist one co-author credit for a merged PR (idempotent on repository, number, lower(login))."""
        if not _LOGIN.fullmatch(github_login):
            raise ValueError("Invalid GitHub login")
        label_list = _strings(list(labels or []))
        file_list = _strings(list(files or []))
        uid = int(github_user_id) if isinstance(github_user_id, int) and github_user_id > 0 else 0
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pull_request_coauthors (
                    repository, number, github_login_lower, github_login, github_user_id,
                    merged_at, title, labels_json, files_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, number, github_login_lower) DO UPDATE SET
                    github_login = excluded.github_login,
                    github_user_id = CASE
                        WHEN excluded.github_user_id > 0 THEN excluded.github_user_id
                        ELSE pull_request_coauthors.github_user_id
                    END,
                    merged_at = excluded.merged_at,
                    title = CASE
                        WHEN excluded.title != '' THEN excluded.title
                        ELSE pull_request_coauthors.title
                    END,
                    labels_json = CASE
                        WHEN excluded.labels_json = '[]' AND pull_request_coauthors.labels_json != '[]'
                        THEN pull_request_coauthors.labels_json
                        ELSE excluded.labels_json
                    END,
                    files_json = CASE
                        WHEN excluded.files_json = '[]' AND pull_request_coauthors.files_json != '[]'
                        THEN pull_request_coauthors.files_json
                        ELSE excluded.files_json
                    END
                """,
                (
                    repository,
                    number,
                    github_login.strip().lower(),
                    github_login.strip(),
                    uid,
                    merged_at,
                    (title or "")[:300],
                    json.dumps(label_list),
                    json.dumps(file_list),
                ),
            )
            self._conn.commit()

    def get_pull(self, repository: str, number: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM merged_pull_requests WHERE repository = ? AND number = ?",
                (repository, number),
            ).fetchone()
        return _pull_dict(row) if row else None

    @staticmethod
    def _merge_author_pull_rows(primary_rows: list[sqlite3.Row], coauthor_rows: list[sqlite3.Row]) -> list[dict]:
        by_number: dict[int, dict] = {}
        for row in primary_rows:
            item = _pull_dict(row)
            by_number[int(item["number"])] = item
        for row in coauthor_rows:
            num = int(row["number"])
            co_labels = json.loads(row["labels_json"])
            co_files = json.loads(row["files_json"])
            existing = by_number.get(num)
            if existing is not None:
                # Never double-count a PR that is already credited to this author; merge any missing metadata.
                if co_labels:
                    existing["labels"] = list(dict.fromkeys([*existing["labels"], *co_labels]))
                if co_files:
                    existing["files"] = list(dict.fromkeys([*existing["files"], *co_files]))
                continue
            by_number[num] = {
                "repository": row["repository"],
                "number": num,
                "github_user_id": int(row["github_user_id"] or 0),
                "github_login": row["github_login"],
                "merged_at": row["merged_at"],
                "title": row["title"],
                "labels": co_labels,
                "files": co_files,
                "shoutout_at": None,
                "invite_commented_at": None,
                "is_coauthor": True,
            }
        return sorted(by_number.values(), key=lambda item: (str(item["merged_at"]), int(item["number"])))

    def pulls_for_author(
        self,
        repository: str,
        github_user_id: int,
        *,
        github_login: str | None = None,
    ) -> list[dict]:
        login_key = (github_login or "").strip().lower()
        with self._lock:
            if login_key:
                primary_rows = self._conn.execute(
                    """
                    SELECT * FROM merged_pull_requests
                    WHERE lower(repository) = lower(?) AND (github_user_id = ? OR lower(github_login) = ?)
                    ORDER BY merged_at, number
                    """,
                    (repository, github_user_id, login_key),
                ).fetchall()
            else:
                primary_rows = self._conn.execute(
                    """
                    SELECT * FROM merged_pull_requests
                    WHERE lower(repository) = lower(?) AND github_user_id = ?
                    ORDER BY merged_at, number
                    """,
                    (repository, github_user_id),
                ).fetchall()
            if not login_key and primary_rows:
                login_key = str(primary_rows[-1]["github_login"] or "").strip().lower()
            if login_key and github_user_id > 0:
                coauthor_rows = self._conn.execute(
                    """
                    SELECT * FROM pull_request_coauthors
                    WHERE lower(repository) = lower(?) AND (github_user_id = ? OR github_login_lower = ?)
                    ORDER BY merged_at, number
                    """,
                    (repository, github_user_id, login_key),
                ).fetchall()
            elif github_user_id > 0:
                coauthor_rows = self._conn.execute(
                    """
                    SELECT * FROM pull_request_coauthors
                    WHERE lower(repository) = lower(?) AND github_user_id = ?
                    ORDER BY merged_at, number
                    """,
                    (repository, github_user_id),
                ).fetchall()
            elif login_key:
                coauthor_rows = self._conn.execute(
                    """
                    SELECT * FROM pull_request_coauthors
                    WHERE lower(repository) = lower(?) AND github_login_lower = ?
                    ORDER BY merged_at, number
                    """,
                    (repository, login_key),
                ).fetchall()
            else:
                coauthor_rows = []
        return self._merge_author_pull_rows(primary_rows, coauthor_rows)

    def pulls_for_author_login(self, repository: str, github_login: str) -> list[dict]:
        key = (github_login or "").strip().lower()
        if not key:
            return []
        with self._lock:
            primary_rows = self._conn.execute(
                """
                SELECT * FROM merged_pull_requests
                WHERE lower(repository) = lower(?) AND lower(github_login) = ?
                ORDER BY merged_at, number
                """,
                (repository, key),
            ).fetchall()
            coauthor_rows = self._conn.execute(
                """
                SELECT * FROM pull_request_coauthors
                WHERE lower(repository) = lower(?) AND github_login_lower = ?
                ORDER BY merged_at, number
                """,
                (repository, key),
            ).fetchall()
        return self._merge_author_pull_rows(primary_rows, coauthor_rows)

    def all_pull_authors(self, repository: str, *, merged_since: str | None = None) -> list[dict]:
        """Return distinct PR authors and co-authors stored for ``repository``, deduplicated by PR number."""
        with self._lock:
            if merged_since:
                primary_rows = self._conn.execute(
                    """
                    SELECT github_user_id, github_login, number, merged_at
                    FROM merged_pull_requests
                    WHERE repository = ? AND merged_at >= ?
                    """,
                    (repository, merged_since),
                ).fetchall()
                coauthor_rows = self._conn.execute(
                    """
                    SELECT github_user_id, github_login, number, merged_at
                    FROM pull_request_coauthors
                    WHERE repository = ? AND merged_at >= ?
                    """,
                    (repository, merged_since),
                ).fetchall()
            else:
                primary_rows = self._conn.execute(
                    """
                    SELECT github_user_id, github_login, number, merged_at
                    FROM merged_pull_requests
                    WHERE repository = ?
                    """,
                    (repository,),
                ).fetchall()
                coauthor_rows = self._conn.execute(
                    """
                    SELECT github_user_id, github_login, number, merged_at
                    FROM pull_request_coauthors
                    WHERE repository = ?
                    """,
                    (repository,),
                ).fetchall()

        by_uid: dict[int, dict] = {}
        uid_by_login: dict[str, int] = {}
        by_login_only: dict[str, dict] = {}

        def _absorb(target: dict, uid: int, login: str, number: int, merged_at: str) -> None:
            target["numbers"].add(number)
            key = (merged_at, number)
            if key >= target["latest_key"]:
                target["latest_key"] = key
                target["github_login"] = login
                target["last_merged_at"] = merged_at
            if uid > 0 and target["github_user_id"] <= 0:
                target["github_user_id"] = uid

        for row in (*primary_rows, *coauthor_rows):
            uid = int(row["github_user_id"] or 0)
            login = str(row["github_login"] or "").strip()
            if not login:
                continue
            login_key = login.lower()
            num = int(row["number"])
            merged_at = str(row["merged_at"] or "")
            if uid > 0:
                entry = by_uid.get(uid)
                if entry is None:
                    entry = {
                        "github_user_id": uid,
                        "github_login": login,
                        "numbers": set(),
                        "last_merged_at": merged_at,
                        "latest_key": (merged_at, num),
                    }
                    by_uid[uid] = entry
                uid_by_login[login_key] = uid
                _absorb(entry, uid, login, num, merged_at)
            else:
                existing_uid = uid_by_login.get(login_key)
                if existing_uid is not None:
                    _absorb(by_uid[existing_uid], existing_uid, login, num, merged_at)
                else:
                    entry = by_login_only.get(login_key)
                    if entry is None:
                        entry = {
                            "github_user_id": 0,
                            "github_login": login,
                            "numbers": set(),
                            "last_merged_at": merged_at,
                            "latest_key": (merged_at, num),
                        }
                        by_login_only[login_key] = entry
                    _absorb(entry, 0, login, num, merged_at)

        # Merge any login-only entries whose login later resolved to a known github_user_id.
        merged_entries: list[dict] = list(by_uid.values())
        for login_key, entry in by_login_only.items():
            resolved_uid = uid_by_login.get(login_key)
            if resolved_uid is not None:
                target = by_uid[resolved_uid]
                target["numbers"].update(entry["numbers"])
                if entry["latest_key"] > target["latest_key"]:
                    target["latest_key"] = entry["latest_key"]
                    target["github_login"] = entry["github_login"]
                    target["last_merged_at"] = entry["last_merged_at"]
            else:
                merged_entries.append(entry)

        merged_entries.sort(
            key=lambda item: (str(item["last_merged_at"]), int(item["github_user_id"]), str(item["github_login"]).lower()),
            reverse=True,
        )
        return [
            {
                "github_user_id": int(entry["github_user_id"]),
                "github_login": str(entry["github_login"]),
                "pull_count": len(entry["numbers"]),
                "last_merged_at": str(entry["last_merged_at"] or ""),
            }
            for entry in merged_entries
        ]

    def pull_count(self, repository: str | None = None) -> int:
        with self._lock:
            if repository is None:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM merged_pull_requests").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM merged_pull_requests WHERE repository = ?",
                    (repository,),
                ).fetchone()
        return int(row["n"])

    def latest_pull_merged_at(self, repository: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(merged_at) AS latest FROM merged_pull_requests WHERE repository = ?",
                (repository,),
            ).fetchone()
        if row is None or not row["latest"]:
            return None
        return str(row["latest"])

    def grant_keys(self, discord_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role_key FROM role_grants WHERE discord_id = ?",
                (discord_id,),
            ).fetchall()
        return {row["role_key"] for row in rows}

    def grants_for_discord(self, discord_id: str) -> list[dict]:
        if not is_discord_id(discord_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT discord_id, role_key, role_name, granted_at, announced_at
                FROM role_grants
                WHERE discord_id = ?
                ORDER BY granted_at ASC, role_key ASC
                """,
                (discord_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_grants_for_discord(self, discord_id: str) -> list[str]:
        """Delete all role_grants rows for ``discord_id`` and return the deleted role keys."""
        if not is_discord_id(discord_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT role_key FROM role_grants WHERE discord_id = ?",
                (discord_id,),
            ).fetchall()
            keys = [row["role_key"] for row in rows]
            if keys:
                self._conn.execute("DELETE FROM role_grants WHERE discord_id = ?", (discord_id,))
                self._conn.commit()
        return keys

    def record_grant(
        self,
        discord_id: str,
        role_key: str,
        role_name: str,
        granted_at: str,
        *,
        announced_at: str | None = None,
    ) -> bool:
        """Insert a grant. Return False when this Discord user already has the role key."""
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO role_grants (discord_id, role_key, role_name, granted_at, announced_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (discord_id, role_key, role_name, granted_at, announced_at),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def unannounced_grants(self, discord_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role_key, role_name FROM role_grants
                WHERE discord_id = ? AND announced_at IS NULL
                ORDER BY granted_at, role_key
                """,
                (discord_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def all_unannounced_grants(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT discord_id, role_key, role_name, granted_at FROM role_grants
                WHERE announced_at IS NULL
                ORDER BY granted_at, discord_id, role_key
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def all_granted_discord_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT discord_id FROM role_grants ORDER BY discord_id"
            ).fetchall()
        return [str(row["discord_id"]) for row in rows]

    def delete_grant(self, discord_id: str, role_key: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM role_grants WHERE discord_id = ? AND role_key = ?",
                (discord_id, role_key),
            )
            self._conn.commit()
        return cur.rowcount > 0

    def mark_grants_announced(self, discord_id: str, role_keys: list[str], announced_at: str) -> None:
        if not role_keys:
            return
        with self._lock:
            self._conn.executemany(
                """
                UPDATE role_grants SET announced_at = ?
                WHERE discord_id = ? AND role_key = ? AND announced_at IS NULL
                """,
                [(announced_at, discord_id, key) for key in role_keys],
            )
            self._conn.commit()

    def weekly_announced_role_keys(
        self,
        repository: str,
        discord_id: str,
        *,
        exclude_week_key: str | None = None,
    ) -> set[str]:
        """Return role keys already called out for ``discord_id`` in an earlier weekly shoutout."""
        repo = (repository or "").strip().lower()
        uid = str(discord_id or "").strip()
        if not repo or not is_discord_id(uid):
            return set()
        skip_week = (exclude_week_key or "").strip().upper()
        with self._lock:
            if skip_week:
                rows = self._conn.execute(
                    """
                    SELECT role_key FROM weekly_role_callouts
                    WHERE lower(repository) = ? AND discord_id = ? AND upper(week_key) != ?
                    """,
                    (repo, uid, skip_week),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT role_key FROM weekly_role_callouts
                    WHERE lower(repository) = ? AND discord_id = ?
                    """,
                    (repo, uid),
                ).fetchall()
        return {str(row["role_key"]).strip() for row in rows if row["role_key"]}

    def record_weekly_role_callouts(
        self,
        repository: str,
        week_key: str,
        callouts: list[tuple[str, str]] | tuple[tuple[str, str], ...],
        announced_at: str,
    ) -> int:
        """Persist role keys called out in a published weekly shoutout so later weeks do not repeat them."""
        repo = (repository or "").strip()
        wk = (week_key or "").strip().upper()
        if not repo or not wk or not callouts:
            return 0
        rows_to_insert: list[tuple[str, str, str, str, str]] = []
        seen: set[tuple[str, str]] = set()
        for discord_id, role_key in callouts:
            uid = str(discord_id or "").strip()
            rkey = str(role_key or "").strip()
            if not is_discord_id(uid) or not rkey or (uid, rkey) in seen:
                continue
            seen.add((uid, rkey))
            rows_to_insert.append((repo, uid, rkey, wk, announced_at))
        if not rows_to_insert:
            return 0
        inserted = 0
        with self._lock:
            for params in rows_to_insert:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO weekly_role_callouts (
                        repository, discord_id, role_key, week_key, announced_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    params,
                )
                inserted += int(cur.rowcount or 0)
            self._conn.commit()
        return inserted

    def mark_shoutout(self, repository: str, number: int, shoutout_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE merged_pull_requests SET shoutout_at = ?
                WHERE repository = ? AND number = ? AND shoutout_at IS NULL
                """,
                (shoutout_at, repository, number),
            )
            self._conn.commit()

    def claim_invite(self, repository: str, number: int) -> bool:
        """Reserve the one invite comment for this PR. False if one was already sent or claimed."""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE merged_pull_requests SET invite_commented_at = ?
                WHERE repository = ? AND number = ? AND invite_commented_at IS NULL
                """,
                (_INVITE_PENDING, repository, number),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def finish_invite(self, repository: str, number: int, commented_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE merged_pull_requests SET invite_commented_at = ?
                WHERE repository = ? AND number = ? AND invite_commented_at = ?
                """,
                (commented_at, repository, number, _INVITE_PENDING),
            )
            self._conn.commit()

    def release_invite(self, repository: str, number: int) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE merged_pull_requests SET invite_commented_at = NULL
                WHERE repository = ? AND number = ? AND invite_commented_at = ?
                """,
                (repository, number, _INVITE_PENDING),
            )
            self._conn.commit()

    def backfill_done(self, repository: str, window_start: str, window_end: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM backfill_windows
                WHERE repository = ? AND window_start = ? AND window_end = ?
                """,
                (repository, window_start, window_end),
            ).fetchone()
        return row is not None

    def mark_backfill_done(self, repository: str, window_start: str, window_end: str, completed_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO backfill_windows (repository, window_start, window_end, completed_at)
                VALUES (?, ?, ?, ?)
                """,
                (repository, window_start, window_end, completed_at),
            )
            self._conn.execute(
                """
                DELETE FROM backfill_window_progress
                WHERE repository = ? AND window_start = ? AND window_end = ?
                """,
                (repository, window_start, window_end),
            )
            self._conn.commit()

    def backfill_windows_done_count(self, repository: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM backfill_windows WHERE repository = ?",
                (repository,),
            ).fetchone()
        return int(row["n"]) if row else 0

    def get_backfill_window_progress(
        self,
        repository: str,
        window_start: str,
        window_end: str,
    ) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT state_json, updated_at FROM backfill_window_progress
                WHERE repository = ? AND window_start = ? AND window_end = ?
                """,
                (repository, window_start, window_end),
            ).fetchone()
        if row is None:
            return None
        try:
            state = json.loads(row["state_json"])
        except (TypeError, ValueError):
            return None
        if not isinstance(state, dict):
            return None
        state["_updated_at"] = str(row["updated_at"] or "")
        return state

    def set_backfill_window_progress(
        self,
        repository: str,
        window_start: str,
        window_end: str,
        state: dict,
        updated_at: str,
    ) -> None:
        payload = {k: v for k, v in state.items() if not str(k).startswith("_")}
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO backfill_window_progress (
                    repository, window_start, window_end, state_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repository, window_start, window_end) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (repository, window_start, window_end, json.dumps(payload), updated_at),
            )
            self._conn.commit()

    def clear_backfill_window_progress(
        self,
        repository: str,
        window_start: str,
        window_end: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                DELETE FROM backfill_window_progress
                WHERE repository = ? AND window_start = ? AND window_end = ?
                """,
                (repository, window_start, window_end),
            )
            self._conn.commit()

    def save_contributor_role_snapshots(
        self,
        repository: str,
        rows: list[dict],
        updated_at: str,
        *,
        replace_all: bool = False,
    ) -> None:
        """Persist per-contributor qualifying roles and Discord match status."""
        with self._lock:
            if replace_all:
                self._conn.execute(
                    "DELETE FROM contributor_role_snapshots WHERE repository = ?",
                    (repository,),
                )
            params = []
            for item in rows:
                login = str(item.get("github_login") or "").strip()
                if not login:
                    continue
                roles = _strings(list(item.get("roles") or []))
                uid = int(item.get("github_user_id") or 0)
                authored = max(0, int(item.get("authored_prs") or 0))
                coauthor = max(0, int(item.get("coauthor_credits") or 0))
                total = max(authored + coauthor, int(item.get("total_prs") or 0))
                max_month = max(0, int(item.get("max_prs_in_month") or 0))
                discord_id = str(item.get("discord_id") or "").strip()
                in_discord = 1 if (item.get("in_discord") and discord_id) else 0
                params.append((
                    repository,
                    login.lower(),
                    login,
                    uid if uid > 0 else 0,
                    authored,
                    coauthor,
                    total,
                    max_month,
                    json.dumps(roles),
                    in_discord,
                    discord_id if in_discord else "",
                    updated_at,
                ))
            if params:
                self._conn.executemany(
                    """
                    INSERT INTO contributor_role_snapshots (
                        repository, github_login_lower, github_login, github_user_id,
                        authored_prs, coauthor_credits, total_prs, max_prs_in_month,
                        roles_json, in_discord, discord_id, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(repository, github_login_lower) DO UPDATE SET
                        github_login = excluded.github_login,
                        github_user_id = excluded.github_user_id,
                        authored_prs = excluded.authored_prs,
                        coauthor_credits = excluded.coauthor_credits,
                        total_prs = excluded.total_prs,
                        max_prs_in_month = excluded.max_prs_in_month,
                        roles_json = excluded.roles_json,
                        in_discord = excluded.in_discord,
                        discord_id = excluded.discord_id,
                        updated_at = excluded.updated_at
                    """,
                    params,
                )
            self._conn.commit()

    def get_contributor_role_snapshot(self, repository: str, github_login: str) -> dict | None:
        """Return the persisted contributor role snapshot for one login, if present."""
        repo = (repository or "").strip().lower()
        login_key = (github_login or "").strip().lower()
        if not repo or not login_key:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT github_login, github_user_id, authored_prs, coauthor_credits,
                       total_prs, max_prs_in_month, roles_json, in_discord, discord_id, updated_at
                FROM contributor_role_snapshots
                WHERE lower(repository) = ? AND github_login_lower = ?
                """,
                (repo, login_key),
            ).fetchone()
        if row is None:
            return None
        try:
            roles = json.loads(row["roles_json"])
            if not isinstance(roles, list):
                roles = []
        except ValueError:
            roles = []
        return {
            "github_login": str(row["github_login"]),
            "github_user_id": int(row["github_user_id"] or 0),
            "authored_prs": int(row["authored_prs"] or 0),
            "coauthor_credits": int(row["coauthor_credits"] or 0),
            "total_prs": int(row["total_prs"] or 0),
            "max_prs_in_month": int(row["max_prs_in_month"] or 0),
            "roles": roles,
            "in_discord": bool(row["in_discord"]),
            "discord_id": str(row["discord_id"] or ""),
            "updated_at": str(row["updated_at"] or ""),
        }

    def list_contributor_role_snapshots(
        self,
        repository: str,
        *,
        role_key: str | None = None,
        in_discord: bool | None = None,
    ) -> list[dict]:
        """Return persisted contributor role snapshots ordered by total_prs descending."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT github_login, github_user_id, authored_prs, coauthor_credits,
                       total_prs, max_prs_in_month, roles_json, in_discord, discord_id, updated_at
                FROM contributor_role_snapshots
                WHERE repository = ?
                ORDER BY total_prs DESC, authored_prs DESC, github_login_lower ASC
                """,
                (repository,),
            ).fetchall()
        result: list[dict] = []
        wanted_role = (role_key or "").strip().lower()
        if wanted_role == "all":
            wanted_role = ""
        for row in rows:
            roles = json.loads(row["roles_json"])
            if wanted_role and wanted_role not in roles:
                continue
            matched = bool(row["in_discord"])
            if in_discord is not None and matched != bool(in_discord):
                continue
            result.append({
                "github_login": str(row["github_login"]),
                "github_user_id": int(row["github_user_id"] or 0),
                "authored_prs": int(row["authored_prs"] or 0),
                "coauthor_credits": int(row["coauthor_credits"] or 0),
                "total_prs": int(row["total_prs"] or 0),
                "max_prs_in_month": int(row["max_prs_in_month"] or 0),
                "roles": roles,
                "in_discord": matched,
                "discord_id": str(row["discord_id"] or ""),
                "updated_at": str(row["updated_at"] or ""),
            })
        return result

    def contributor_role_summary(self, repository: str) -> dict:
        """Aggregate totals and Discord match counts across persisted contributor role snapshots."""
        rows = self.list_contributor_role_snapshots(repository)
        by_role: dict[str, dict[str, int]] = {}
        total_in_discord = 0
        latest_updated = ""
        for row in rows:
            matched = bool(row["in_discord"])
            if matched:
                total_in_discord += 1
            if row["updated_at"] > latest_updated:
                latest_updated = row["updated_at"]
            for rkey in row["roles"]:
                bucket = by_role.setdefault(str(rkey), {"total": 0, "in_discord": 0})
                bucket["total"] += 1
                if matched:
                    bucket["in_discord"] += 1
        return {
            "total_eligible": len(rows),
            "total_in_discord": total_in_discord,
            "by_role": by_role,
            "updated_at": latest_updated,
        }

    def review_cursor(self, channel_id: str) -> str | None:
        if not is_discord_id(channel_id):
            raise ValueError("Invalid Discord channel id")
        with self._lock:
            row = self._conn.execute(
                "SELECT last_message_id FROM review_cursors WHERE channel_id = ?",
                (channel_id,),
            ).fetchone()
        return row["last_message_id"] if row else None

    def set_review_cursor(self, channel_id: str, message_id: str) -> None:
        if not is_discord_id(channel_id) or not is_discord_id(message_id):
            raise ValueError("Invalid Discord message id")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_cursors (channel_id, last_message_id) VALUES (?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET last_message_id = excluded.last_message_id
                """,
                (channel_id, message_id),
            )
            self._conn.commit()

    def advance_review_cursor(self, channel_id: str, message_id: str) -> None:
        """Advance a channel's review cursor forward only (never backwards)."""
        if not is_discord_id(channel_id) or not is_discord_id(message_id):
            return
        with self._lock:
            row = self._conn.execute(
                "SELECT last_message_id FROM review_cursors WHERE channel_id = ?",
                (channel_id,),
            ).fetchone()
            if row is not None and is_discord_id(row["last_message_id"]):
                if int(message_id) <= int(row["last_message_id"]):
                    return
            self._conn.execute(
                """
                INSERT INTO review_cursors (channel_id, last_message_id) VALUES (?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET last_message_id = excluded.last_message_id
                """,
                (channel_id, message_id),
            )
            self._conn.commit()

    def _migrate_review_threads_drop_unique_thread_id(self) -> None:
        """Allow multiple PR rows to share one Discord thread (e.g. a message linking 2+ PRs)."""
        has_unique_thread_id = False
        for idx in self._conn.execute("PRAGMA index_list(review_threads)").fetchall():
            if not idx["unique"]:
                continue
            cols = [
                col["name"]
                for col in self._conn.execute(f'PRAGMA index_info("{idx["name"]}")').fetchall()
            ]
            if cols == ["thread_id"]:
                has_unique_thread_id = True
                break
        if not has_unique_thread_id:
            return
        logging.info("Migrating review_threads table to allow multiple PRs per Discord thread")
        existing_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(review_threads)").fetchall()
        }
        target_cols = (
            "repository",
            "number",
            "channel_id",
            "message_id",
            "thread_id",
            "created_at",
            "last_reviewed_at",
            "last_followup_at",
            "head_sha",
        )
        select_exprs = ", ".join(
            col if col in existing_cols else f"NULL AS {col}"
            for col in target_cols
        )
        self._conn.execute(
            """
            CREATE TABLE review_threads_new (
                repository TEXT NOT NULL,
                number INTEGER NOT NULL,
                channel_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_reviewed_at TEXT,
                last_followup_at TEXT,
                head_sha TEXT,
                PRIMARY KEY (repository, number)
            )
            """
        )
        self._conn.execute(
            f"""
            INSERT INTO review_threads_new ({", ".join(target_cols)})
            SELECT {select_exprs}
            FROM review_threads
            """
        )
        self._conn.execute("DROP TABLE review_threads")
        self._conn.execute("ALTER TABLE review_threads_new RENAME TO review_threads")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS review_threads_thread_id ON review_threads (thread_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS review_threads_message ON review_threads (channel_id, message_id)"
        )
        self._conn.commit()

    def review_thread(self, repository: str, number: int) -> dict | None:
        self._review_key(repository, number)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM review_threads WHERE repository = ? AND number = ?",
                (repository, number),
            ).fetchone()
        return dict(row) if row else None

    def review_threads_by_discord(self, thread_id: str) -> list[dict]:
        if not is_discord_id(thread_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM review_threads WHERE thread_id = ? ORDER BY created_at ASC, number ASC",
                (thread_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def review_thread_by_discord(self, thread_id: str) -> dict | None:
        rows = self.review_threads_by_discord(thread_id)
        return rows[0] if rows else None

    def review_thread_by_message(self, channel_id: str, message_id: str) -> dict | None:
        if not is_discord_id(channel_id) or not is_discord_id(message_id):
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM review_threads
                WHERE channel_id = ? AND message_id = ?
                ORDER BY created_at ASC, number ASC
                LIMIT 1
                """,
                (channel_id, message_id),
            ).fetchone()
        return dict(row) if row else None

    def incomplete_review_threads(self, repository: str, *, since_iso: str) -> list[dict]:
        """Return review_threads created since ``since_iso`` that never finished a review."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM review_threads
                WHERE lower(repository) = lower(?)
                  AND last_reviewed_at IS NULL
                  AND created_at >= ?
                ORDER BY created_at ASC, number ASC
                """,
                (repository, since_iso),
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert_review_request(
        self,
        *,
        repository: str,
        number: int,
        channel_id: str,
        message_id: str,
        status: str = "pending",
        source: str = "new",
        now_iso: str,
    ) -> None:
        self._review_key(repository, number)
        if not is_discord_id(channel_id) or not is_discord_id(message_id):
            raise ValueError("Invalid Discord id for review request")
        if status not in {"pending", "done", "failed"}:
            raise ValueError("Invalid review request status")
        completed_at = now_iso if status == "done" else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_requests (
                    repository, number, channel_id, message_id, status, source,
                    attempts, last_error, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, '', ?, ?, ?)
                ON CONFLICT(repository, number, message_id) DO UPDATE SET
                    status = CASE
                        WHEN review_requests.status = 'done' THEN 'done'
                        ELSE excluded.status
                    END,
                    source = CASE
                        WHEN review_requests.status = 'done' THEN review_requests.source
                        ELSE excluded.source
                    END,
                    updated_at = excluded.updated_at,
                    completed_at = COALESCE(review_requests.completed_at, excluded.completed_at)
                """,
                (repository, number, channel_id, message_id, status, source, now_iso, now_iso, completed_at),
            )
            self._conn.commit()

    def get_review_request(self, repository: str, number: int, message_id: str) -> dict | None:
        self._review_key(repository, number)
        if not is_discord_id(message_id):
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM review_requests
                WHERE repository = ? AND number = ? AND message_id = ?
                """,
                (repository, number, message_id),
            ).fetchone()
        return dict(row) if row else None

    def mark_review_request(
        self,
        repository: str,
        number: int,
        message_id: str,
        status: str,
        *,
        error: str = "",
        updated_at: str,
        increment_attempts: bool = False,
    ) -> None:
        self._review_key(repository, number)
        if not is_discord_id(message_id):
            return
        if status not in {"pending", "done", "failed"}:
            raise ValueError("Invalid review request status")
        clean_error = str(error or "")[:500]
        completed_at = updated_at if status == "done" else None
        inc = 1 if increment_attempts else 0
        with self._lock:
            self._conn.execute(
                """
                UPDATE review_requests
                SET status = ?,
                    last_error = ?,
                    updated_at = ?,
                    attempts = attempts + ?,
                    completed_at = CASE
                        WHEN ? = 'done' THEN COALESCE(completed_at, ?)
                        ELSE completed_at
                    END
                WHERE repository = ? AND number = ? AND message_id = ?
                """,
                (status, clean_error, updated_at, inc, status, completed_at, repository, number, message_id),
            )
            self._conn.commit()

    def pending_review_requests(
        self,
        repository: str,
        *,
        since_iso: str,
        max_attempts: int = 3,
    ) -> list[dict]:
        """Return pending or failed review requests from ``since_iso`` with attempts below ``max_attempts``."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM review_requests
                WHERE lower(repository) = lower(?)
                  AND status IN ('pending', 'failed')
                  AND updated_at >= ?
                  AND attempts < ?
                ORDER BY created_at ASC, number ASC
                """,
                (repository, since_iso, max(1, int(max_attempts))),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_review_thread(
        self,
        *,
        repository: str,
        number: int,
        channel_id: str,
        message_id: str,
        thread_id: str,
        created_at: str,
    ) -> None:
        self._review_key(repository, number)
        if not all(is_discord_id(value) for value in (channel_id, message_id, thread_id)):
            raise ValueError("Invalid Discord id for a review thread")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_threads (
                    repository, number, channel_id, message_id, thread_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, number) DO UPDATE SET
                    channel_id = excluded.channel_id,
                    message_id = excluded.message_id,
                    thread_id = excluded.thread_id
                """,
                (repository, number, channel_id, message_id, thread_id, created_at),
            )
            self._conn.commit()

    def mark_followup(self, repository: str, number: int, followed_at: str) -> None:
        self._review_key(repository, number)
        with self._lock:
            self._conn.execute(
                "UPDATE review_threads SET last_followup_at = ? WHERE repository = ? AND number = ?",
                (followed_at, repository, number),
            )
            self._conn.commit()

    def claim_daily_run(self, day: str, limit: int) -> bool:
        """Reserve one agent run for a UTC day. ``limit`` 0 means unlimited."""
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) or not isinstance(limit, int) or limit < 0:
            raise ValueError("Invalid review budget")
        if limit == 0:
            return True
        with self._lock:
            self._conn.execute(
                "INSERT INTO review_budget (day, runs) VALUES (?, 0) ON CONFLICT(day) DO NOTHING",
                (day,),
            )
            cursor = self._conn.execute(
                "UPDATE review_budget SET runs = runs + 1 WHERE day = ? AND runs < ?",
                (day, limit),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def trigger_posted(self, repository: str, number: int, head_sha: str, body: str) -> bool:
        self._review_key(repository, number)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM review_triggers
                WHERE repository = ? AND number = ? AND head_sha = ? AND body = ?
                """,
                (repository, number, head_sha, body),
            ).fetchone()
        return row is not None

    def triggers_since(self, repository: str, number: int, since: str) -> int:
        self._review_key(repository, number)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS n FROM review_triggers
                WHERE repository = ? AND number = ? AND posted_at >= ?
                """,
                (repository, number, since),
            ).fetchone()
        return int(row["n"])

    def save_trigger(self, repository: str, number: int, head_sha: str, body: str, posted_at: str) -> None:
        self._review_key(repository, number)
        if not re.fullmatch(r"[0-9a-f]{40}", head_sha or ""):
            raise ValueError("Invalid head sha")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_triggers (repository, number, head_sha, body, posted_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repository, number, head_sha, body) DO NOTHING
                """,
                (repository, number, head_sha, body, posted_at),
            )
            self._conn.commit()

    def merged_week_posted(self, repository: str, week_key: str) -> bool:
        return self.merged_week_info(repository, week_key) is not None

    def merged_week_info(self, repository: str, week_key: str) -> dict | None:
        """Return ``{"week_key", "posted_at", "via"}`` if this week was already recorded."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT week_key, posted_at, via
                FROM merged_weeks
                WHERE lower(repository) = lower(?) AND week_key = ?
                ORDER BY posted_at DESC
                LIMIT 1
                """,
                (repository, week_key),
            ).fetchone()
        return dict(row) if row else None

    def clear_merged_week(self, repository: str, week_key: str) -> bool:
        """Delete a recorded week entry so a forced manual catch-up can repost cleanly."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM merged_weeks WHERE lower(repository) = lower(?) AND week_key = ?",
                (repository, week_key),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def last_merged_week(
        self,
        repository: str,
        *,
        exclude_week_key: str | None = None,
    ) -> dict | None:
        """Return the most recent posted weekly summary for ``repository``."""
        with self._lock:
            if exclude_week_key:
                row = self._conn.execute(
                    """
                    SELECT week_key, posted_at, via
                    FROM merged_weeks
                    WHERE lower(repository) = lower(?) AND week_key != ?
                    ORDER BY posted_at DESC
                    LIMIT 1
                    """,
                    (repository, exclude_week_key),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT week_key, posted_at, via
                    FROM merged_weeks
                    WHERE lower(repository) = lower(?)
                    ORDER BY posted_at DESC
                    LIMIT 1
                    """,
                    (repository,),
                ).fetchone()
        return dict(row) if row else None

    def mark_merged_week(
        self,
        repository: str,
        week_key: str,
        posted_at: str,
        *,
        via: str = "scheduler",
        replace: bool = False,
    ) -> bool:
        """Return False when this week was already recorded (unless ``replace=True``)."""
        with self._lock:
            if replace:
                self._conn.execute(
                    "DELETE FROM merged_weeks WHERE lower(repository) = lower(?) AND week_key = ?",
                    (repository, week_key),
                )
                cursor = self._conn.execute(
                    """
                    INSERT INTO merged_weeks (repository, week_key, posted_at, via)
                    VALUES (?, ?, ?, ?)
                    """,
                    (repository, week_key, posted_at, via),
                )
                self._conn.commit()
                return cursor.rowcount == 1
            existing = self._conn.execute(
                "SELECT 1 FROM merged_weeks WHERE lower(repository) = lower(?) AND week_key = ?",
                (repository, week_key),
            ).fetchone()
            if existing is not None:
                return False
            cursor = self._conn.execute(
                """
                INSERT INTO merged_weeks (repository, week_key, posted_at, via)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(repository, week_key) DO NOTHING
                """,
                (repository, week_key, posted_at, via),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def get_confirmed_match(self, github_login: str) -> dict | None:
        key = (github_login or "").strip().lower()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                FROM github_discord_matches
                WHERE github_login = ?
                """,
                (key,),
            ).fetchone()
        return dict(row) if row else None

    def save_confirmed_match(
        self,
        github_login: str,
        discord_id: str,
        *,
        method: str,
        confidence: float,
        matched_at: str,
        github_user_id: int | None = None,
        evidence: str | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        key = (github_login or "").strip().lower()
        if not key or not _LOGIN.fullmatch(key) or not is_discord_id(discord_id):
            raise ValueError("Invalid GitHub login or Discord id")
        uid = github_user_id if isinstance(github_user_id, int) and github_user_id > 0 else None
        if isinstance(evidence, (list, tuple)):
            ev_text = json.dumps([str(item) for item in evidence if str(item).strip()])
        else:
            ev_text = str(evidence or "")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO github_discord_matches (
                    github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(github_login) DO UPDATE SET
                    github_user_id = COALESCE(excluded.github_user_id, github_discord_matches.github_user_id),
                    discord_id = excluded.discord_id,
                    method = excluded.method,
                    confidence = excluded.confidence,
                    matched_at = excluded.matched_at,
                    evidence = CASE WHEN excluded.evidence != '' THEN excluded.evidence ELSE github_discord_matches.evidence END
                """,
                (key, uid, discord_id, str(method), float(confidence), matched_at, ev_text),
            )
            self._conn.commit()

    def all_confirmed_matches(self, *, matched_since: str | None = None) -> list[dict]:
        with self._lock:
            if matched_since:
                rows = self._conn.execute(
                    """
                    SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                    FROM github_discord_matches
                    WHERE matched_at >= ?
                    ORDER BY github_login
                    """,
                    (matched_since,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                    FROM github_discord_matches
                    ORDER BY github_login
                    """
                ).fetchall()
        return [dict(row) for row in rows]

    def confirmed_matches_by_method(self, method: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                FROM github_discord_matches
                WHERE method = ?
                ORDER BY github_login
                """,
                (str(method),),
            ).fetchall()
        return [dict(row) for row in rows]

    def confirmed_match_for_discord(self, discord_id: str) -> dict | None:
        if not is_discord_id(discord_id):
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                FROM github_discord_matches
                WHERE discord_id = ?
                ORDER BY matched_at DESC
                LIMIT 1
                """,
                (discord_id,),
            ).fetchone()
        return dict(row) if row else None

    def confirmed_matches_for_discord(self, discord_id: str) -> list[dict]:
        if not is_discord_id(discord_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                FROM github_discord_matches
                WHERE discord_id = ?
                ORDER BY matched_at DESC, github_login ASC
                """,
                (discord_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_confirmed_match(self, github_login: str) -> bool:
        key = (github_login or "").strip().lower()
        if not key:
            return False
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM github_discord_matches WHERE github_login = ?",
                (key,),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def delete_confirmed_matches_for_discord(self, discord_id: str) -> list[dict]:
        """Delete all github_discord_matches rows for ``discord_id`` and return the deleted rows."""
        if not is_discord_id(discord_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence
                FROM github_discord_matches
                WHERE discord_id = ?
                ORDER BY github_login ASC
                """,
                (discord_id,),
            ).fetchall()
            deleted = [dict(row) for row in rows]
            if deleted:
                self._conn.execute(
                    "DELETE FROM github_discord_matches WHERE discord_id = ?",
                    (discord_id,),
                )
                self._conn.commit()
        return deleted

    def add_match_rejection(
        self,
        github_login: str,
        discord_id: str,
        rejected_at: str,
        *,
        rejected_by: str = "",
        reason: str = "",
    ) -> None:
        key = (github_login or "").strip().lower()
        if not key or not is_discord_id(discord_id):
            raise ValueError("Invalid GitHub login or Discord id")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO match_rejections (github_login, discord_id, rejected_at, rejected_by, reason)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(github_login, discord_id) DO UPDATE SET
                    rejected_at = excluded.rejected_at,
                    rejected_by = excluded.rejected_by,
                    reason = excluded.reason
                """,
                (key, discord_id, str(rejected_at), str(rejected_by or ""), str(reason or "")),
            )
            self._conn.commit()

    def remove_match_rejection(self, github_login: str, discord_id: str) -> bool:
        key = (github_login or "").strip().lower()
        if not key or not is_discord_id(discord_id):
            return False
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM match_rejections WHERE github_login = ? AND discord_id = ?",
                (key, discord_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def is_match_rejected(self, github_login: str, discord_id: str) -> bool:
        key = (github_login or "").strip().lower()
        if not key or not is_discord_id(discord_id):
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM match_rejections WHERE github_login = ? AND discord_id = ?",
                (key, discord_id),
            ).fetchone()
        return row is not None

    def all_match_rejections(self) -> set[tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT github_login, discord_id FROM match_rejections"
            ).fetchall()
        return {(str(row["github_login"]).lower(), str(row["discord_id"])) for row in rows}

    def match_rejections_for_discord(self, discord_id: str) -> list[dict]:
        if not is_discord_id(discord_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT github_login, discord_id, rejected_at, rejected_by, reason
                FROM match_rejections
                WHERE discord_id = ?
                ORDER BY rejected_at DESC, github_login ASC
                """,
                (discord_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_cached_github_user(self, github_login: str) -> dict | None:
        key = (github_login or "").strip().lower()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT github_login, name, blog, twitter_username, bio, email_local,
                       commit_name, profile_json, fetched_at
                FROM github_users_cache
                WHERE github_login = ?
                """,
                (key,),
            ).fetchone()
        return dict(row) if row else None

    def save_cached_github_user(
        self,
        github_login: str,
        *,
        name: str = "",
        blog: str = "",
        twitter_username: str = "",
        bio: str = "",
        email_local: str = "",
        commit_name: str = "",
        profile_json: str = "",
        fetched_at: str,
    ) -> None:
        key = (github_login or "").strip().lower()
        if not key or not _LOGIN.fullmatch(key):
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO github_users_cache (
                    github_login, name, blog, twitter_username, bio, email_local,
                    commit_name, profile_json, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(github_login) DO UPDATE SET
                    name = excluded.name,
                    blog = excluded.blog,
                    twitter_username = excluded.twitter_username,
                    bio = excluded.bio,
                    email_local = excluded.email_local,
                    commit_name = CASE
                        WHEN excluded.commit_name != '' THEN excluded.commit_name
                        ELSE github_users_cache.commit_name
                    END,
                    profile_json = CASE
                        WHEN excluded.profile_json != '' THEN excluded.profile_json
                        ELSE github_users_cache.profile_json
                    END,
                    fetched_at = excluded.fetched_at
                """,
                (
                    key,
                    (name or "")[:200],
                    (blog or "")[:300],
                    (twitter_username or "")[:100],
                    (bio or "")[:400],
                    (email_local or "")[:120],
                    (commit_name or "")[:200],
                    (profile_json or "")[:16000],
                    fetched_at,
                ),
            )
            self._conn.commit()

    def mark_review_done(
        self,
        repository: str,
        number: int,
        reviewed_at: str,
        head_sha: str,
        *,
        raised_issues: list[dict] | list[str] | tuple | None = None,
        verdict: str | None = None,
    ) -> None:
        self._review_key(repository, number)
        if not re.fullmatch(r"[0-9a-f]{40}", head_sha or ""):
            head_sha = ""
        updates = ["last_reviewed_at = ?", "head_sha = ?"]
        params: list[object] = [reviewed_at, head_sha or None]
        if raised_issues is not None:
            updates.append("raised_issues_json = ?")
            params.append(json.dumps(list(raised_issues), ensure_ascii=False))
            updates.append("rechecked_sha = NULL")
        if verdict is not None:
            updates.append("last_verdict = ?")
            params.append(str(verdict)[:80])
        params.extend([repository, number])
        with self._lock:
            self._conn.execute(
                f"UPDATE review_threads SET {', '.join(updates)} WHERE repository = ? AND number = ?",
                tuple(params),
            )
            if verdict:
                # Append-only copy of what Aria said, because review_threads is overwritten by
                # every re-review and recheck and outcome learning needs the first verdict.
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO review_findings_log
                        (repository, number, head_sha, verdict, issues_json, reviewed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        repository,
                        number,
                        head_sha or "",
                        str(verdict)[:80],
                        json.dumps(list(raised_issues or []), ensure_ascii=False),
                        reviewed_at,
                    ),
                )
            self._conn.commit()

    def review_findings_history(self, repository: str, number: int) -> list[dict]:
        """Every recorded Aria verdict for a PR, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT repository, number, head_sha, verdict, issues_json, reviewed_at
                FROM review_findings_log
                WHERE repository = ? AND number = ?
                ORDER BY reviewed_at ASC
                """,
                (repository, number),
            ).fetchall()
        return [dict(row) for row in rows]

    def reviewed_threads_for_outcomes(self, repository: str) -> list[dict]:
        """Review threads that carry a recorded verdict, oldest review first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT repository, number, thread_id, last_reviewed_at, head_sha,
                       raised_issues_json, last_verdict, merged_at, merge_commit_sha, closed_unmerged_at
                FROM review_threads
                WHERE lower(repository) = ?
                  AND last_reviewed_at IS NOT NULL
                  AND last_verdict IS NOT NULL AND last_verdict != ''
                ORDER BY last_reviewed_at ASC, number ASC
                """,
                (repository.strip().lower(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def review_outcomes_map(self, repository: str) -> dict[int, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM review_outcomes WHERE lower(repository) = ?",
                (repository.strip().lower(),),
            ).fetchall()
        return {int(row["number"]): dict(row) for row in rows}

    def save_review_outcome(
        self,
        repository: str,
        number: int,
        *,
        outcome: str = "",
        label: str = "",
        case_id: str = "",
        state: str = "watching",
        next_check_at: str = "",
        checked_at: str = "",
        labelled_at: str = "",
        detail: str = "",
        error: str = "",
    ) -> None:
        """Upsert the outcome-learning tracking row for a reviewed PR (idempotent)."""
        self._review_key(repository, number)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_outcomes (
                    repository, number, outcome, label, case_id, state, next_check_at,
                    checked_at, labelled_at, detail, attempts, last_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (repository, number) DO UPDATE SET
                    outcome = excluded.outcome,
                    label = CASE WHEN excluded.label != '' THEN excluded.label ELSE review_outcomes.label END,
                    case_id = CASE WHEN excluded.case_id != '' THEN excluded.case_id ELSE review_outcomes.case_id END,
                    state = excluded.state,
                    next_check_at = excluded.next_check_at,
                    checked_at = excluded.checked_at,
                    labelled_at = CASE WHEN excluded.labelled_at != '' THEN excluded.labelled_at ELSE review_outcomes.labelled_at END,
                    detail = excluded.detail,
                    attempts = CASE WHEN excluded.last_error != '' THEN review_outcomes.attempts + 1 ELSE 0 END,
                    last_error = excluded.last_error
                """,
                (
                    repository,
                    number,
                    outcome,
                    label,
                    case_id,
                    state,
                    next_check_at,
                    checked_at,
                    labelled_at,
                    str(detail or "")[:500],
                    1 if error else 0,
                    str(error or "")[:300],
                ),
            )
            self._conn.commit()

    def review_outcome_counts(self, repository: str) -> dict[str, int]:
        """Counts of outcome-learning rows by ``label`` (plus ``pending`` and ``skipped``)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT CASE
                         WHEN label != '' THEN label
                         WHEN state = 'final' THEN 'skipped'
                         ELSE 'pending'
                       END AS bucket, COUNT(*) AS n
                FROM review_outcomes
                WHERE lower(repository) = ?
                GROUP BY bucket
                """,
                (repository.strip().lower(),),
            ).fetchall()
        return {str(row["bucket"]): int(row["n"]) for row in rows}

    def mark_review_recheck_done(
        self,
        repository: str,
        number: int,
        *,
        checked_at: str,
        head_sha: str,
        remaining_issues: list[dict] | list[str] | tuple | None = None,
    ) -> None:
        """Persist the latest re-checked head SHA and any remaining open issues for a review thread."""
        self._review_key(repository, number)
        if not re.fullmatch(r"[0-9a-f]{40}", head_sha or ""):
            raise ValueError("Invalid head sha")
        updates = ["head_sha = ?", "rechecked_sha = ?", "last_followup_at = ?"]
        params: list[object] = [head_sha, head_sha, checked_at]
        if remaining_issues is not None:
            updates.append("raised_issues_json = ?")
            params.append(json.dumps(list(remaining_issues), ensure_ascii=False))
        params.extend([repository, number])
        with self._lock:
            self._conn.execute(
                f"UPDATE review_threads SET {', '.join(updates)} WHERE repository = ? AND number = ?",
                tuple(params),
            )
            self._conn.commit()

    def recheck_candidate_review_threads(self, repository: str) -> list[dict]:
        """Return open review threads with a recorded reviewed SHA and open raised issues."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM review_threads
                WHERE lower(repository) = lower(?)
                  AND merged_at IS NULL
                  AND closed_unmerged_at IS NULL
                  AND head_sha IS NOT NULL
                  AND head_sha != ''
                  AND raised_issues_json IS NOT NULL
                  AND raised_issues_json != ''
                  AND raised_issues_json != '[]'
                ORDER BY created_at ASC, number ASC
                """,
                (repository,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_pr_board_item(self, project_id: str, repository: str, pr_number: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT project_id, repository, pr_number, pr_node_id, item_id, status, pr_updated_at, synced_at
                FROM pr_board_items
                WHERE project_id = ? AND repository = ? AND pr_number = ?
                """,
                (project_id, repository, pr_number),
            ).fetchone()
        return dict(row) if row else None

    def upsert_pr_board_item(
        self,
        project_id: str,
        repository: str,
        pr_number: int,
        pr_node_id: str,
        item_id: str,
        status: str,
        pr_updated_at: str,
        synced_at: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pr_board_items (
                    project_id, repository, pr_number, pr_node_id, item_id, status, pr_updated_at, synced_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, repository, pr_number) DO UPDATE SET
                    pr_node_id = excluded.pr_node_id,
                    item_id = excluded.item_id,
                    status = excluded.status,
                    pr_updated_at = excluded.pr_updated_at,
                    synced_at = excluded.synced_at
                """,
                (project_id, repository, pr_number, pr_node_id, item_id, status, pr_updated_at, synced_at),
            )
            self._conn.commit()

    def pr_board_status_counts(self, project_id: str, repository: str) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM pr_board_items
                WHERE project_id = ? AND repository = ?
                GROUP BY status
                """,
                (project_id, repository),
            ).fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}

    def get_pr_board_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM pr_board_meta WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row else None

    def set_pr_board_meta(self, key: str, value: str, updated_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pr_board_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, updated_at),
            )
            self._conn.commit()

    def get_roles_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM roles_poller_meta WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row else None

    def set_roles_meta(self, key: str, value: str, updated_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO roles_poller_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, updated_at),
            )
            self._conn.commit()

    def roles_day_completed(self, repository: str, run_date: str) -> bool:
        return self.roles_day_info(repository, run_date) is not None

    def roles_day_info(self, repository: str, run_date: str) -> dict | None:
        """Return daily roles run metadata if ``run_date`` (YYYY-MM-DD) already completed."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT run_date, completed_at, via, prs_discovered, roles_granted
                FROM roles_daily_runs
                WHERE lower(repository) = lower(?) AND run_date = ?
                ORDER BY completed_at DESC
                LIMIT 1
                """,
                (repository, run_date),
            ).fetchone()
        return dict(row) if row else None

    def mark_roles_day(
        self,
        repository: str,
        run_date: str,
        completed_at: str,
        *,
        via: str = "scheduler",
        prs_discovered: int = 0,
        roles_granted: int = 0,
    ) -> bool:
        """Record a completed daily contributor-roles run. Returns False if already marked."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT 1 FROM roles_daily_runs WHERE lower(repository) = lower(?) AND run_date = ?",
                (repository, run_date),
            ).fetchone()
            if existing is not None:
                return False
            cursor = self._conn.execute(
                """
                INSERT INTO roles_daily_runs (
                    repository, run_date, completed_at, via, prs_discovered, roles_granted
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, run_date) DO NOTHING
                """,
                (
                    repository,
                    run_date,
                    completed_at,
                    via,
                    int(prs_discovered),
                    int(roles_granted),
                ),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def get_author_merged_count(self, repository: str, github_login: str) -> dict | None:
        key = (github_login or "").strip().lower()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT repository, github_login, github_user_id, total_count, fetched_at
                FROM author_merged_counts
                WHERE repository = ? AND github_login = ?
                """,
                (repository, key),
            ).fetchone()
        return dict(row) if row else None

    def set_author_merged_count(
        self,
        repository: str,
        github_login: str,
        total_count: int,
        fetched_at: str,
        *,
        github_user_id: int | None = None,
    ) -> None:
        key = (github_login or "").strip().lower()
        if not key or not _LOGIN.fullmatch(key):
            raise ValueError("Invalid GitHub login")
        if not isinstance(total_count, int) or total_count < 0:
            raise ValueError("Invalid merged PR count")
        uid = github_user_id if isinstance(github_user_id, int) and github_user_id > 0 else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO author_merged_counts (
                    repository, github_login, github_user_id, total_count, fetched_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repository, github_login) DO UPDATE SET
                    github_user_id = COALESCE(excluded.github_user_id, author_merged_counts.github_user_id),
                    total_count = excluded.total_count,
                    fetched_at = excluded.fetched_at
                """,
                (repository, key, uid, total_count, fetched_at),
            )
            self._conn.commit()

    def increment_author_merged_count(
        self,
        repository: str,
        github_login: str,
        delta: int = 1,
    ) -> int | None:
        """Increment a cached lifetime merged PR count if present. Returns new total or None."""
        key = (github_login or "").strip().lower()
        if not key or delta <= 0:
            return None
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE author_merged_counts
                SET total_count = total_count + ?
                WHERE repository = ? AND github_login = ?
                """,
                (delta, repository, key),
            )
            if cursor.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT total_count FROM author_merged_counts WHERE repository = ? AND github_login = ?",
                (repository, key),
            ).fetchone()
            self._conn.commit()
        return int(row["total_count"]) if row else None

    def record_pr_link_poster(
        self,
        repo: str,
        pr_number: int,
        discord_id: str,
        message_id: str,
        ts: str,
        *,
        message_text: str = "",
        source: str = "",
        channel_id: str = "",
    ) -> bool:
        """Record a non-bot Discord user who posted a PR link. Returns True if newly inserted."""
        norm_repo = (repo or "").strip().lower()
        if (
            not _REPO.fullmatch(norm_repo)
            or not isinstance(pr_number, int)
            or pr_number <= 0
            or not is_discord_id(str(discord_id or ""))
            or not is_discord_id(str(message_id or ""))
        ):
            return False
        clean_source = str(source or "").strip().lower()[:40]
        clean_channel = str(channel_id or "").strip()
        if not is_discord_id(clean_channel):
            clean_channel = ""
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO pr_link_posters (
                    repo, pr_number, discord_id, message_id, ts, message_text, source, channel_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_repo,
                    pr_number,
                    str(discord_id),
                    str(message_id),
                    str(ts or ""),
                    (message_text or "")[:500],
                    clean_source,
                    clean_channel,
                ),
            )
            if cursor.rowcount == 0 and clean_channel:
                self._conn.execute(
                    """
                    UPDATE pr_link_posters
                    SET channel_id = ?
                    WHERE repo = ? AND pr_number = ? AND message_id = ? AND channel_id = ''
                    """,
                    (clean_channel, norm_repo, pr_number, str(message_id)),
                )
            self._conn.commit()
        return cursor.rowcount > 0

    def has_pr_link_poster_message(self, repo: str, pr_number: int, message_id: str) -> bool:
        norm_repo = (repo or "").strip().lower()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM pr_link_posters
                WHERE repo = ? AND pr_number = ? AND message_id = ?
                """,
                (norm_repo, pr_number, str(message_id)),
            ).fetchone()
        return row is not None

    def pr_link_posters_for_pulls(self, repo: str, pr_numbers: list[int] | set[int]) -> list[dict]:
        """Return all pr_link_posters rows matching ``repo`` and any PR in ``pr_numbers``."""
        norm_repo = (repo or "").strip().lower()
        nums = sorted({int(n) for n in pr_numbers if isinstance(n, int) and n > 0})
        if not norm_repo or not nums:
            return []
        out: list[dict] = []
        with self._lock:
            for offset in range(0, len(nums), 500):
                chunk = nums[offset: offset + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"""
                    SELECT
                        repo, pr_number, discord_id, message_id, ts, message_text, source, channel_id,
                        EXISTS(
                            SELECT 1 FROM review_threads rt
                            WHERE lower(rt.repository) = lower(pr_link_posters.repo)
                              AND rt.number = pr_link_posters.pr_number
                              AND rt.message_id = pr_link_posters.message_id
                        ) AS from_review_thread
                    FROM pr_link_posters
                    WHERE repo = ? AND pr_number IN ({placeholders})
                    ORDER BY pr_number ASC, ts ASC, message_id ASC
                    """,
                    [norm_repo, *chunk],
                ).fetchall()
                out.extend(dict(row) for row in rows)
        return out

    def pr_link_posters_for_discord(self, repo: str, discord_id: str) -> list[dict]:
        """Return all pr_link_posters rows posted by ``discord_id`` in ``repo``."""
        norm_repo = (repo or "").strip().lower()
        if not norm_repo or not is_discord_id(discord_id):
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    repo, pr_number, discord_id, message_id, ts, message_text, source, channel_id,
                    EXISTS(
                        SELECT 1 FROM review_threads rt
                        WHERE lower(rt.repository) = lower(pr_link_posters.repo)
                          AND rt.number = pr_link_posters.pr_number
                          AND rt.message_id = pr_link_posters.message_id
                    ) AS from_review_thread
                FROM pr_link_posters
                WHERE repo = ? AND discord_id = ?
                ORDER BY pr_number ASC, ts ASC, message_id ASC
                """,
                (norm_repo, discord_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def all_pr_link_posters(self, repo: str) -> list[dict]:
        """Return all pr_link_posters rows for ``repo``."""
        norm_repo = (repo or "").strip().lower()
        if not norm_repo:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    repo, pr_number, discord_id, message_id, ts, message_text, source, channel_id,
                    EXISTS(
                        SELECT 1 FROM review_threads rt
                        WHERE lower(rt.repository) = lower(pr_link_posters.repo)
                          AND rt.number = pr_link_posters.pr_number
                          AND rt.message_id = pr_link_posters.message_id
                    ) AS from_review_thread
                FROM pr_link_posters
                WHERE repo = ?
                ORDER BY pr_number ASC, ts ASC, message_id ASC
                """,
                (norm_repo,),
            ).fetchall()
        return [dict(row) for row in rows]

    def pr_authors_for_numbers(self, repository: str, pr_numbers: list[int] | set[int]) -> dict[int, str]:
        """Return ``{pr_number: lowercased_github_login}`` for merged PRs stored in SQLite."""
        nums = sorted({int(n) for n in pr_numbers if isinstance(n, int) and n > 0})
        if not repository or not nums:
            return {}
        out: dict[int, str] = {}
        with self._lock:
            for offset in range(0, len(nums), 500):
                chunk = nums[offset: offset + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"""
                    SELECT number, github_login
                    FROM merged_pull_requests
                    WHERE lower(repository) = lower(?) AND number IN ({placeholders})
                    """,
                    [repository, *chunk],
                ).fetchall()
                for row in rows:
                    login = str(row["github_login"] or "").strip().lower()
                    if login:
                        out[int(row["number"])] = login
        return out

    def pr_link_posters_count(self, repo: str | None = None) -> int:
        with self._lock:
            if repo is None:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM pr_link_posters").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM pr_link_posters WHERE repo = ?",
                    (repo.strip().lower(),),
                ).fetchone()
        return int(row["n"]) if row else 0

    def claim_pr(self, repository: str, number: int, claimed_by: str, claimed_at: str) -> None:
        """Record the maintainer who picked up a Discord-shared pull request.

        One claim per PR. Claiming again replaces the previous name.
        """
        norm = (repository or "").strip().lower()
        if not _REPO.fullmatch(norm) or not isinstance(number, int) or number <= 0:
            raise ValueError("Invalid pull request")
        name = normalize_claim_name(claimed_by)
        when = str(claimed_at or "").strip()
        if not when or len(when) > 40:
            raise ValueError("Missing claim timestamp")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pr_claims (repository, number, claimed_by, claimed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(repository, number) DO UPDATE SET
                    claimed_by = excluded.claimed_by,
                    claimed_at = excluded.claimed_at
                """,
                (norm, number, name, when),
            )
            self._conn.commit()

    def release_pr_claim(self, repository: str, number: int) -> bool:
        """Clear a pickup claim. Returns True when a row was removed."""
        norm = (repository or "").strip().lower()
        if not _REPO.fullmatch(norm) or not isinstance(number, int) or number <= 0:
            return False
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM pr_claims WHERE repository = ? AND number = ?",
                (norm, number),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def pr_claims(self, repository: str) -> list[dict]:
        """Return pickup claims for ``repository``."""
        norm = (repository or "").strip().lower()
        if not norm:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT repository, number, claimed_by, claimed_at
                FROM pr_claims
                WHERE repository = ?
                ORDER BY number ASC
                """,
                (norm,),
            ).fetchall()
        return [dict(row) for row in rows]

    def pr_todo_cards(self, repository: str) -> list[dict]:
        """Return persisted Kanban board cards for ``repository``."""
        norm = (repository or "").strip().lower()
        if not norm:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT repository, number, stage, maintainer, notes, source, added_at, updated_at
                FROM pr_todo_cards
                WHERE repository = ?
                ORDER BY number ASC
                """,
                (norm,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_pr_todo_card(self, repository: str, number: int) -> dict | None:
        """Return one persisted Kanban card merged with its ``pr_claims`` row, if any."""
        norm = (repository or "").strip().lower()
        if not _REPO.fullmatch(norm) or isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            return None
        with self._lock:
            card = self._conn.execute(
                """
                SELECT repository, number, stage, maintainer, notes, source, added_at, updated_at
                FROM pr_todo_cards
                WHERE repository = ? AND number = ?
                """,
                (norm, number),
            ).fetchone()
            claim = self._conn.execute(
                """
                SELECT claimed_by, claimed_at
                FROM pr_claims
                WHERE repository = ? AND number = ?
                """,
                (norm, number),
            ).fetchone()
        if card is None and claim is None:
            return None
        return {
            "repository": norm,
            "number": number,
            "stage": str(card["stage"]) if card else "",
            "claimed_by": str(claim["claimed_by"]) if claim else "",
            "claimed_at": str(claim["claimed_at"]) if claim else "",
            "maintainer": str(card["maintainer"]) if card else "",
            "notes": str(card["notes"]) if card else "",
            "source": str(card["source"]) if card else "",
            "added_at": str(card["added_at"]) if card else "",
            "updated_at": str(card["updated_at"]) if card else "",
        }

    def upsert_pr_todo_card(
        self,
        repository: str,
        number: int,
        *,
        stage: object = _TODO_UNSET,
        claimed_by: object = _TODO_UNSET,
        maintainer: object = _TODO_UNSET,
        notes: object = _TODO_UNSET,
        source: object = _TODO_UNSET,
        updated_at: str = "",
    ) -> dict:
        """Create or partially update a Kanban board card (and sync ``pr_claims`` when ``claimed_by`` is provided)."""
        norm = (repository or "").strip().lower()
        if (
            not _REPO.fullmatch(norm)
            or isinstance(number, bool)
            or not isinstance(number, int)
            or number <= 0
            or number > 10_000_000
        ):
            raise ValueError("Invalid pull request")
        when = str(updated_at or "").strip()
        if not when:
            when = iso(datetime.now(UTC))
        if len(when) > 40:
            raise ValueError("Missing or invalid card timestamp")

        new_stage: str | None = None
        if stage is not _TODO_UNSET:
            new_stage = normalize_todo_stage(stage, allow_empty=True)
        new_claimed_by: str | None = None
        if claimed_by is not _TODO_UNSET:
            new_claimed_by = normalize_optional_claim_name(claimed_by, field_name="Assignee")
        new_maintainer: str | None = None
        if maintainer is not _TODO_UNSET:
            new_maintainer = normalize_optional_claim_name(maintainer, field_name="Maintainer")
        new_notes: str | None = None
        if notes is not _TODO_UNSET:
            new_notes = normalize_todo_notes(notes)
        new_source: str | None = None
        if source is not _TODO_UNSET:
            raw_source = str(source or "").strip().lower()
            if raw_source not in {"", "discord", "manual"}:
                raise ValueError("Invalid card source")
            new_source = raw_source

        with self._lock:
            existing_card = self._conn.execute(
                """
                SELECT stage, maintainer, notes, source, added_at, updated_at
                FROM pr_todo_cards
                WHERE repository = ? AND number = ?
                """,
                (norm, number),
            ).fetchone()
            existing_claim = self._conn.execute(
                """
                SELECT claimed_by, claimed_at
                FROM pr_claims
                WHERE repository = ? AND number = ?
                """,
                (norm, number),
            ).fetchone()

            eff_stage = new_stage if new_stage is not None else (str(existing_card["stage"]) if existing_card else "")
            eff_maintainer = (
                new_maintainer
                if new_maintainer is not None
                else (str(existing_card["maintainer"]) if existing_card else "")
            )
            eff_notes = new_notes if new_notes is not None else (str(existing_card["notes"]) if existing_card else "")
            prev_source = str(existing_card["source"]) if existing_card else ""
            if new_source is not None:
                eff_source = prev_source if prev_source == "discord" else (new_source or prev_source)
            else:
                eff_source = prev_source
            prev_added_at = str(existing_card["added_at"]) if existing_card else ""
            eff_added_at = prev_added_at or (when if eff_source == "manual" else "")

            if new_claimed_by is not None:
                if new_claimed_by:
                    self._conn.execute(
                        """
                        INSERT INTO pr_claims (repository, number, claimed_by, claimed_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(repository, number) DO UPDATE SET
                            claimed_by = excluded.claimed_by,
                            claimed_at = excluded.claimed_at
                        """,
                        (norm, number, new_claimed_by, when),
                    )
                    eff_claimed_by = new_claimed_by
                    eff_claimed_at = when
                else:
                    self._conn.execute(
                        "DELETE FROM pr_claims WHERE repository = ? AND number = ?",
                        (norm, number),
                    )
                    eff_claimed_by = ""
                    eff_claimed_at = ""
            else:
                eff_claimed_by = str(existing_claim["claimed_by"]) if existing_claim else ""
                eff_claimed_at = str(existing_claim["claimed_at"]) if existing_claim else ""

            self._conn.execute(
                """
                INSERT INTO pr_todo_cards (
                    repository, number, stage, maintainer, notes, source, added_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, number) DO UPDATE SET
                    stage = excluded.stage,
                    maintainer = excluded.maintainer,
                    notes = excluded.notes,
                    source = excluded.source,
                    added_at = excluded.added_at,
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    number,
                    eff_stage,
                    eff_maintainer,
                    eff_notes,
                    eff_source,
                    eff_added_at,
                    when,
                ),
            )
            self._conn.commit()
        return {
            "repository": norm,
            "number": number,
            "stage": eff_stage,
            "claimed_by": eff_claimed_by,
            "claimed_at": eff_claimed_at,
            "maintainer": eff_maintainer,
            "notes": eff_notes,
            "source": eff_source,
            "added_at": eff_added_at,
            "updated_at": when,
        }

    def all_review_threads(self, repository: str | None = None) -> list[dict]:
        with self._lock:
            if repository is None:
                rows = self._conn.execute(
                    """
                    SELECT repository, number, channel_id, message_id, thread_id, created_at
                    FROM review_threads
                    ORDER BY number DESC
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT repository, number, channel_id, message_id, thread_id, created_at
                    FROM review_threads
                    WHERE lower(repository) = ?
                    ORDER BY number DESC
                    """,
                    (repository.strip().lower(),),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_match_attempt(self, login: str) -> dict | None:
        key = (login or "").strip().lower()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT login, attempted_at, signature, outcome
                FROM match_attempts
                WHERE login = ?
                """,
                (key,),
            ).fetchone()
        return dict(row) if row else None

    def save_match_attempt(
        self,
        login: str,
        *,
        attempted_at: str,
        signature: str,
        outcome: str,
    ) -> None:
        key = (login or "").strip().lower()
        if not key:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO match_attempts (login, attempted_at, signature, outcome)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(login) DO UPDATE SET
                    attempted_at = excluded.attempted_at,
                    signature = excluded.signature,
                    outcome = excluded.outcome
                """,
                (key, str(attempted_at), str(signature), str(outcome)),
            )
            self._conn.commit()

    def delete_match_attempt(self, login: str) -> None:
        key = (login or "").strip().lower()
        if not key:
            return
        with self._lock:
            self._conn.execute("DELETE FROM match_attempts WHERE login = ?", (key,))
            self._conn.commit()

    @staticmethod
    def _snowflake_int(raw: object) -> int:
        text = str(raw or "").strip()
        return int(text) if text.isdigit() else 0

    @classmethod
    def _decode_identity_note(cls, row) -> dict:
        data = dict(row)
        try:
            ev = json.loads(data.get("evidence_json") or "[]")
            evidence = [str(item) for item in ev if str(item).strip()] if isinstance(ev, list) else []
        except ValueError:
            evidence = []
        try:
            links = json.loads(data.get("message_links_json") or "[]")
            message_links = [str(item) for item in links if str(item).strip()] if isinstance(links, list) else []
        except ValueError:
            message_links = []
        last_scanned = str(data.get("last_message_id") or "").strip()
        last_seen = str(data.get("last_seen_message_id") or "").strip()
        needs_refresh = cls._snowflake_int(last_seen) > cls._snowflake_int(last_scanned)
        raw_login = data.get("inferred_github_login")
        inferred = str(raw_login).strip().lower() if isinstance(raw_login, str) and raw_login.strip() else None
        return {
            "discord_id": str(data["discord_id"]),
            "inferred_github_login": inferred,
            "evidence": evidence,
            "message_links": message_links,
            "confidence": float(data.get("confidence") or 0.0),
            "last_message_id": last_scanned,
            "last_seen_message_id": last_seen,
            "messages_scanned": int(data.get("messages_scanned") or 0),
            "updated_at": str(data.get("updated_at") or ""),
            "needs_refresh": needs_refresh,
        }

    def get_member_identity_note(self, discord_id: str) -> dict | None:
        uid = str(discord_id or "").strip()
        if not is_discord_id(uid):
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT discord_id, inferred_github_login, evidence_json, message_links_json,
                       confidence, last_message_id, last_seen_message_id, messages_scanned, updated_at
                FROM member_identity_notes
                WHERE discord_id = ?
                """,
                (uid,),
            ).fetchone()
        return self._decode_identity_note(row) if row else None

    def save_member_identity_note(
        self,
        discord_id: str,
        *,
        inferred_github_login: str | None,
        evidence: list[str] | tuple[str, ...] = (),
        message_links: list[str] | tuple[str, ...] = (),
        confidence: float = 0.0,
        last_message_id: str = "",
        messages_scanned: int = 0,
        updated_at: str,
    ) -> None:
        uid = str(discord_id or "").strip()
        if not is_discord_id(uid):
            return
        inferred = (inferred_github_login or "").strip().lower() or None
        clean_evidence = [str(item).strip()[:300] for item in evidence if str(item).strip()][:20]
        clean_links = [str(item).strip()[:200] for item in message_links if str(item).strip()][:20]
        scanned_id = str(last_message_id or "").strip()
        if scanned_id and not is_discord_id(scanned_id):
            scanned_id = ""
        with self._lock:
            existing = self._conn.execute(
                "SELECT last_seen_message_id FROM member_identity_notes WHERE discord_id = ?",
                (uid,),
            ).fetchone()
            prev_seen = str(existing["last_seen_message_id"] or "") if existing else ""
            seen_id = scanned_id if self._snowflake_int(scanned_id) >= self._snowflake_int(prev_seen) else prev_seen
            self._conn.execute(
                """
                INSERT INTO member_identity_notes (
                    discord_id, inferred_github_login, evidence_json, message_links_json,
                    confidence, last_message_id, last_seen_message_id, messages_scanned, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(discord_id) DO UPDATE SET
                    inferred_github_login = excluded.inferred_github_login,
                    evidence_json = excluded.evidence_json,
                    message_links_json = excluded.message_links_json,
                    confidence = excluded.confidence,
                    last_message_id = excluded.last_message_id,
                    last_seen_message_id = excluded.last_seen_message_id,
                    messages_scanned = excluded.messages_scanned,
                    updated_at = excluded.updated_at
                """,
                (
                    uid,
                    inferred,
                    json.dumps(clean_evidence),
                    json.dumps(clean_links),
                    float(confidence),
                    scanned_id,
                    seen_id,
                    max(0, int(messages_scanned)),
                    str(updated_at),
                ),
            )
            self._conn.commit()

    def note_member_activity(self, discord_id: str, message_id: str) -> bool:
        """Advance ``last_seen_message_id`` on an existing ``member_identity_notes`` row when a new message arrives."""
        uid = str(discord_id or "").strip()
        mid = str(message_id or "").strip()
        if not is_discord_id(uid) or not is_discord_id(mid):
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT last_seen_message_id FROM member_identity_notes WHERE discord_id = ?",
                (uid,),
            ).fetchone()
            if not row:
                return False
            if self._snowflake_int(mid) <= self._snowflake_int(row["last_seen_message_id"]):
                return False
            self._conn.execute(
                "UPDATE member_identity_notes SET last_seen_message_id = ? WHERE discord_id = ?",
                (mid, uid),
            )
            self._conn.commit()
            return True

    def member_identity_notes_for_login(self, github_login: str) -> list[dict]:
        key = (github_login or "").strip().lower()
        if not key:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT discord_id, inferred_github_login, evidence_json, message_links_json,
                       confidence, last_message_id, last_seen_message_id, messages_scanned, updated_at
                FROM member_identity_notes
                WHERE lower(inferred_github_login) = ?
                ORDER BY confidence DESC, updated_at DESC
                """,
                (key,),
            ).fetchall()
        return [self._decode_identity_note(row) for row in rows]

    def all_member_identity_notes(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT discord_id, inferred_github_login, evidence_json, message_links_json,
                       confidence, last_message_id, last_seen_message_id, messages_scanned, updated_at
                FROM member_identity_notes
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [self._decode_identity_note(row) for row in rows]

    def delete_member_identity_note(self, discord_id: str) -> None:
        uid = str(discord_id or "").strip()
        if not is_discord_id(uid):
            return
        with self._lock:
            self._conn.execute("DELETE FROM member_identity_notes WHERE discord_id = ?", (uid,))
            self._conn.commit()

    def acquire_lease(
        self,
        lock_name: str,
        owner_id: str,
        ttl_seconds: float,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Atomically acquire or re-acquire a DB-backed lease lock across processes."""
        name = (lock_name or "").strip()
        owner = (owner_id or "").strip()
        if not name or not owner:
            raise ValueError("Invalid lease lock_name or owner_id")
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        acquired_iso = iso(moment)
        expires_iso = iso(moment + timedelta(seconds=max(1.0, float(ttl_seconds))))
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO job_locks (lock_name, owner_id, acquired_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(lock_name) DO UPDATE SET
                        owner_id = excluded.owner_id,
                        acquired_at = excluded.acquired_at,
                        expires_at = excluded.expires_at
                    WHERE job_locks.owner_id = excluded.owner_id
                       OR job_locks.expires_at <= excluded.acquired_at
                    """,
                    (name, owner, acquired_iso, expires_iso),
                )
                row = self._conn.execute(
                    "SELECT owner_id FROM job_locks WHERE lock_name = ?",
                    (name,),
                ).fetchone()
                return bool(row is not None and row["owner_id"] == owner)

    def renew_lease(
        self,
        lock_name: str,
        owner_id: str,
        ttl_seconds: float,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Extend the lease expiration if still held by ``owner_id``."""
        name = (lock_name or "").strip()
        owner = (owner_id or "").strip()
        if not name or not owner:
            return False
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        expires_iso = iso(moment + timedelta(seconds=max(1.0, float(ttl_seconds))))
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE job_locks SET expires_at = ? WHERE lock_name = ? AND owner_id = ?",
                    (expires_iso, name, owner),
                )
                return cur.rowcount > 0

    def release_lease(self, lock_name: str, owner_id: str) -> None:
        """Release a DB-backed lease lock only if held by ``owner_id``."""
        name = (lock_name or "").strip()
        owner = (owner_id or "").strip()
        if not name or not owner:
            return
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM job_locks WHERE lock_name = ? AND owner_id = ?",
                    (name, owner),
                )

    def get_lease(self, lock_name: str) -> dict | None:
        name = (lock_name or "").strip()
        if not name:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT lock_name, owner_id, acquired_at, expires_at FROM job_locks WHERE lock_name = ?",
                (name,),
            ).fetchone()
        if row is None:
            return None
        return {
            "lock_name": row["lock_name"],
            "owner_id": row["owner_id"],
            "acquired_at": row["acquired_at"],
            "expires_at": row["expires_at"],
        }

    # --- PR review thread lifecycle (merge + release tracking) ---

    def active_lifecycle_review_threads(self, repository: str) -> list[dict]:
        """Return reviewed PR threads not yet released, closed unmerged, or skipped."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM review_threads
                WHERE repository = ?
                  AND last_reviewed_at IS NOT NULL
                  AND TRIM(last_reviewed_at) != ''
                  AND release_notified_at IS NULL
                  AND closed_unmerged_at IS NULL
                  AND lifecycle_skipped_at IS NULL
                ORDER BY created_at ASC, number ASC
                """,
                (repository,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_review_thread_lifecycle_skipped(
        self,
        repository: str,
        number: int,
        *,
        skipped_at: str,
        merged_at: str = "",
        merge_commit_sha: str = "",
    ) -> None:
        self._review_key(repository, number)
        with self._lock:
            self._conn.execute(
                """
                UPDATE review_threads
                SET lifecycle_skipped_at = COALESCE(lifecycle_skipped_at, ?),
                    merged_at = CASE WHEN ? != '' THEN COALESCE(merged_at, ?) ELSE merged_at END,
                    merge_commit_sha = CASE WHEN ? != '' THEN ? ELSE merge_commit_sha END
                WHERE repository = ? AND number = ?
                """,
                (skipped_at, merged_at, merged_at, merge_commit_sha, merge_commit_sha, repository, number),
            )
            self._conn.commit()

    def mark_review_thread_merged(
        self,
        repository: str,
        number: int,
        *,
        merged_at: str,
        merge_commit_sha: str = "",
        notified_at: str | None = None,
    ) -> None:
        self._review_key(repository, number)
        with self._lock:
            self._conn.execute(
                """
                UPDATE review_threads
                SET merged_at = COALESCE(merged_at, ?),
                    merge_commit_sha = CASE WHEN ? != '' THEN ? ELSE merge_commit_sha END,
                    merge_notified_at = COALESCE(merge_notified_at, ?)
                WHERE repository = ? AND number = ?
                """,
                (merged_at, merge_commit_sha, merge_commit_sha, notified_at, repository, number),
            )
            self._conn.commit()

    def mark_review_thread_released(
        self,
        repository: str,
        number: int,
        *,
        release_tag: str,
        release_url: str,
        notified_at: str,
    ) -> None:
        self._review_key(repository, number)
        with self._lock:
            self._conn.execute(
                """
                UPDATE review_threads
                SET release_tag = ?,
                    release_url = ?,
                    release_notified_at = ?
                WHERE repository = ? AND number = ?
                """,
                (release_tag, release_url, notified_at, repository, number),
            )
            self._conn.commit()

    def mark_review_thread_closed_unmerged(
        self,
        repository: str,
        number: int,
        *,
        closed_at: str,
    ) -> None:
        self._review_key(repository, number)
        with self._lock:
            self._conn.execute(
                """
                UPDATE review_threads
                SET closed_unmerged_at = ?
                WHERE repository = ? AND number = ?
                """,
                (closed_at, repository, number),
            )
            self._conn.commit()

    # --- On-demand PR release watches & per-tag PR cache ---

    def get_release_watch(
        self,
        repository: str,
        pr_number: int,
        thread_id: str,
    ) -> dict | None:
        self._review_key(repository, pr_number)
        tid = str(thread_id or "").strip()
        if not tid:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM release_watches
                WHERE repository = ? AND pr_number = ? AND thread_id = ?
                """,
                (repository, pr_number, tid),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_release_watch(
        self,
        repository: str,
        pr_number: int,
        thread_id: str,
        *,
        requester_id: str = "",
        merge_commit_sha: str = "",
        merged_at: str | None = None,
        created_at: str | None = None,
        notified_tag: str | None = None,
        notified_at: str | None = None,
    ) -> dict:
        self._review_key(repository, pr_number)
        tid = str(thread_id or "").strip()
        if not tid:
            raise ValueError("Invalid thread_id for release watch")
        req = str(requester_id or "").strip()
        sha = str(merge_commit_sha or "").strip()
        merged_val = str(merged_at).strip() if merged_at else None
        created_val = str(created_at or "").strip() or iso(datetime.now(UTC))
        tag_val = str(notified_tag).strip() if notified_tag else None
        notified_val = str(notified_at).strip() if notified_at else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO release_watches (
                    repository,
                    pr_number,
                    thread_id,
                    requester_id,
                    merge_commit_sha,
                    merged_at,
                    created_at,
                    notified_tag,
                    notified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, pr_number, thread_id) DO UPDATE SET
                    requester_id = CASE
                        WHEN excluded.requester_id != '' THEN excluded.requester_id
                        ELSE release_watches.requester_id
                    END,
                    merge_commit_sha = CASE
                        WHEN excluded.merge_commit_sha != '' THEN excluded.merge_commit_sha
                        ELSE release_watches.merge_commit_sha
                    END,
                    merged_at = COALESCE(excluded.merged_at, release_watches.merged_at),
                    notified_tag = COALESCE(excluded.notified_tag, release_watches.notified_tag),
                    notified_at = COALESCE(excluded.notified_at, release_watches.notified_at)
                """,
                (
                    repository,
                    pr_number,
                    tid,
                    req,
                    sha,
                    merged_val,
                    created_val,
                    tag_val,
                    notified_val,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT * FROM release_watches
                WHERE repository = ? AND pr_number = ? AND thread_id = ?
                """,
                (repository, pr_number, tid),
            ).fetchone()
        return dict(row) if row is not None else {}

    def list_pending_release_watches(self, repository: str) -> list[dict]:
        """Return release watches for ``repository`` that have not yet been notified."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM release_watches
                WHERE repository = ?
                  AND notified_at IS NULL
                ORDER BY created_at ASC, pr_number ASC
                """,
                (repository,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_release_watch_merge_info(
        self,
        repository: str,
        pr_number: int,
        thread_id: str,
        *,
        merge_commit_sha: str = "",
        merged_at: str | None = None,
    ) -> None:
        self._review_key(repository, pr_number)
        tid = str(thread_id or "").strip()
        if not tid:
            return
        sha = str(merge_commit_sha or "").strip()
        merged_val = str(merged_at).strip() if merged_at else None
        with self._lock:
            self._conn.execute(
                """
                UPDATE release_watches
                SET merge_commit_sha = CASE WHEN ? != '' THEN ? ELSE merge_commit_sha END,
                    merged_at = COALESCE(?, merged_at)
                WHERE repository = ? AND pr_number = ? AND thread_id = ?
                """,
                (sha, sha, merged_val, repository, pr_number, tid),
            )
            self._conn.commit()

    def mark_release_watch_notified(
        self,
        repository: str,
        pr_number: int,
        thread_id: str,
        *,
        notified_tag: str,
        notified_at: str,
    ) -> None:
        self._review_key(repository, pr_number)
        tid = str(thread_id or "").strip()
        if not tid:
            return
        with self._lock:
            self._conn.execute(
                """
                UPDATE release_watches
                SET notified_tag = ?,
                    notified_at = ?
                WHERE repository = ? AND pr_number = ? AND thread_id = ?
                """,
                (str(notified_tag or "").strip(), str(notified_at or "").strip(), repository, pr_number, tid),
            )
            self._conn.commit()

    def get_release_tag_prs(self, repository: str, tag_name: str) -> set[int] | None:
        tag = str(tag_name or "").strip()
        if not repository or not tag:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT pr_numbers_json FROM release_tag_prs
                WHERE repository = ? AND tag_name = ?
                """,
                (repository, tag),
            ).fetchone()
        if row is None:
            return None
        try:
            raw = json.loads(row["pr_numbers_json"] or "[]")
        except (TypeError, ValueError):
            return None
        if not isinstance(raw, list):
            return None
        return {int(n) for n in raw if isinstance(n, int) and n > 0}

    def save_release_tag_prs(
        self,
        repository: str,
        tag_name: str,
        pr_numbers: set[int] | list[int],
        *,
        prev_tag_name: str = "",
        computed_at: str = "",
    ) -> None:
        tag = str(tag_name or "").strip()
        if not repository or not tag:
            return
        cleaned = sorted({int(n) for n in pr_numbers if isinstance(n, int) and n > 0})
        ts = str(computed_at or "").strip() or iso(datetime.now(UTC))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO release_tag_prs (
                    repository,
                    tag_name,
                    prev_tag_name,
                    pr_numbers_json,
                    computed_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repository, tag_name) DO UPDATE SET
                    prev_tag_name = excluded.prev_tag_name,
                    pr_numbers_json = excluded.pr_numbers_json,
                    computed_at = excluded.computed_at
                """,
                (repository, tag, str(prev_tag_name or "").strip(), json.dumps(cleaned), ts),
            )
            self._conn.commit()

    # --- LiteLLM Knowledge Base cache (support_agent) ---

    def kb_meta_get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kb_meta WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def kb_meta_set(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kb_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
            self._conn.commit()

    def save_kb_documents(self, docs: list[dict], *, replace_sources: tuple[str, ...] = ()) -> int:
        """Persist KB documents; optionally replace all rows for ``replace_sources``."""
        with self._lock:
            with self._conn:
                if replace_sources:
                    placeholders = ", ".join("?" for _ in replace_sources)
                    self._conn.execute(
                        f"DELETE FROM kb_documents WHERE source IN ({placeholders})",
                        tuple(replace_sources),
                    )
                for doc in docs:
                    self._conn.execute(
                        """
                        INSERT INTO kb_documents (doc_id, source, title, url, content, fetched_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(doc_id) DO UPDATE SET
                            source = excluded.source,
                            title = excluded.title,
                            url = excluded.url,
                            content = excluded.content,
                            fetched_at = excluded.fetched_at
                        """,
                        (
                            str(doc["doc_id"]),
                            str(doc["source"]),
                            str(doc["title"]),
                            str(doc["url"]),
                            str(doc["content"]),
                            str(doc["fetched_at"]),
                        ),
                    )
        return len(docs)

    def upsert_kb_document(self, doc: dict) -> None:
        self.save_kb_documents([doc])

    def get_kb_document(self, doc_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id, source, title, url, content, fetched_at FROM kb_documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def load_kb_documents(self, *, source: str | None = None) -> list[dict]:
        with self._lock:
            if source:
                rows = self._conn.execute(
                    "SELECT doc_id, source, title, url, content, fetched_at FROM kb_documents WHERE source = ? ORDER BY doc_id ASC",
                    (source,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT doc_id, source, title, url, content, fetched_at FROM kb_documents ORDER BY doc_id ASC"
                ).fetchall()
        return [dict(row) for row in rows]

    def has_support_reply(self, message_id: str) -> bool:
        mid = str(message_id or "").strip()
        if not mid:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM support_replies WHERE message_id = ?",
                (mid,),
            ).fetchone()
        return row is not None

    def has_done_review_message(self, message_id: str) -> bool:
        mid = str(message_id or "").strip()
        if not is_discord_id(mid):
            return False
        with self._lock:
            rows = self._conn.execute(
                "SELECT status FROM review_requests WHERE message_id = ?",
                (mid,),
            ).fetchall()
        return bool(rows) and all(str(row["status"]) == "done" for row in rows)

    def record_support_reply(
        self,
        message_id: str,
        channel_id: str,
        *,
        action: str,
        posted_message_id: str = "",
        replied_at: str,
    ) -> bool:
        mid = str(message_id or "").strip()
        cid = str(channel_id or "").strip()
        if not mid or not cid:
            return False
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO support_replies (
                    message_id, channel_id, action, posted_message_id, replied_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    cid,
                    str(action or "reply").strip() or "reply",
                    str(posted_message_id or "").strip(),
                    str(replied_at or ""),
                ),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def enqueue_feedback_case(
        self,
        dedupe_key: str,
        *,
        pr_number: int,
        kind: str,
        case_json: str,
        source: str = "",
        maintainer: str = "",
        created_at: str,
    ) -> bool:
        """Persist a pending Lens feedback case idempotently by ``dedupe_key``."""
        key = str(dedupe_key or "").strip()
        if not key or not isinstance(pr_number, int) or pr_number <= 0:
            raise ValueError("Invalid feedback queue entry")
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO feedback_queue (
                    dedupe_key, pr_number, kind, case_json, source, maintainer, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    pr_number,
                    str(kind or "pr_review").strip(),
                    str(case_json or ""),
                    str(source or "").strip()[:80],
                    str(maintainer or "").strip()[:80],
                    str(created_at or ""),
                ),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def pending_feedback_cases(self, limit: int = 50) -> list[dict]:
        """Return oldest queued Lens feedback cases awaiting flush."""
        cap = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT dedupe_key, pr_number, kind, case_json, source, maintainer, created_at, attempts, last_error
                FROM feedback_queue
                ORDER BY created_at ASC, dedupe_key ASC
                LIMIT ?
                """,
                (cap,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_feedback_cases(self, dedupe_keys: list[str] | tuple[str, ...]) -> int:
        keys = [str(k).strip() for k in dedupe_keys if str(k).strip()]
        if not keys:
            return 0
        placeholders = ", ".join("?" for _ in keys)
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM feedback_queue WHERE dedupe_key IN ({placeholders})",
                tuple(keys),
            )
            self._conn.commit()
        return int(cursor.rowcount)

    def mark_feedback_attempt(
        self,
        dedupe_keys: list[str] | tuple[str, ...],
        *,
        error: str = "",
    ) -> None:
        keys = [str(k).strip() for k in dedupe_keys if str(k).strip()]
        if not keys:
            return
        placeholders = ", ".join("?" for _ in keys)
        err_text = str(error or "").strip()[:300]
        with self._lock:
            self._conn.execute(
                f"""
                UPDATE feedback_queue
                SET attempts = attempts + 1, last_error = ?
                WHERE dedupe_key IN ({placeholders})
                """,
                (err_text, *keys),
            )
            self._conn.commit()

    def get_feedback_state(self, key: str) -> str | None:
        clean_key = str(key or "").strip()
        if not clean_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM feedback_state WHERE key = ?",
                (clean_key,),
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def set_feedback_state(self, key: str, value: str, updated_at: str) -> None:
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("feedback_state key must be non-empty")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (clean_key, str(value), str(updated_at)),
            )
            self._conn.commit()

    def delete_feedback_state(self, key: str) -> bool:
        clean_key = str(key or "").strip()
        if not clean_key:
            return False
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM feedback_state WHERE key = ?",
                (clean_key,),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def get_e2e_meta(self, key: str) -> str | None:
        clean_key = str(key or "").strip()
        if not clean_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM e2e_meta WHERE key = ?",
                (clean_key,),
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def set_e2e_meta(self, key: str, value: str, updated_at: str) -> None:
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("e2e_meta key must be non-empty")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO e2e_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (clean_key, str(value), str(updated_at)),
            )
            self._conn.commit()

    def reviewed_threads_since(
        self,
        repository: str,
        since_iso: str,
        *,
        limit: int = 20,
    ) -> list[dict]:
        """Return recently reviewed threads with full review metadata, newest first."""
        cap = max(1, min(int(limit), 100))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM review_threads
                WHERE lower(repository) = lower(?)
                  AND last_reviewed_at IS NOT NULL
                  AND last_reviewed_at >= ?
                ORDER BY last_reviewed_at DESC, number DESC
                LIMIT ?
                """,
                (repository, str(since_iso), cap),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_insights_message(
        self,
        guild_id: str,
        day: str,
        channel_id: str,
        channel_name: str,
        member_hash: str,
        *,
        updated_at: str,
        member_count: int | None = None,
    ) -> None:
        """Increment daily message count, per-channel count, and daily hashed active member."""
        gid = str(guild_id or "").strip()
        cid = str(channel_id or "").strip()
        mhash = str(member_hash or "").strip()
        if not gid or not cid or not mhash or not _ISO_DAY.fullmatch(str(day or "")):
            raise ValueError("Invalid insights message parameters")
        count_val = _optional_non_negative_int(member_count)
        clean_name = str(channel_name or "").strip()[:80]
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO insights_daily (guild_id, day, joins, leaves, member_count, messages, updated_at)
                VALUES (?, ?, 0, 0, ?, 1, ?)
                ON CONFLICT(guild_id, day) DO UPDATE SET
                    messages = insights_daily.messages + 1,
                    member_count = COALESCE(insights_daily.member_count, excluded.member_count),
                    updated_at = excluded.updated_at
                """,
                (gid, day, count_val, str(updated_at)),
            )
            self._conn.execute(
                """
                INSERT INTO insights_channel_daily (guild_id, day, channel_id, messages)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(guild_id, day, channel_id) DO UPDATE SET
                    messages = insights_channel_daily.messages + 1
                """,
                (gid, day, cid),
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO insights_active_members (guild_id, day, member_hash)
                VALUES (?, ?, ?)
                """,
                (gid, day, mhash),
            )
            if clean_name:
                self._conn.execute(
                    """
                    INSERT INTO insights_channels (guild_id, channel_id, channel_name, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(guild_id, channel_id) DO UPDATE SET
                        channel_name = excluded.channel_name,
                        updated_at = excluded.updated_at
                    """,
                    (gid, cid, clean_name, str(updated_at)),
                )
            self._conn.commit()

    def record_insights_join(
        self,
        guild_id: str,
        day: str,
        *,
        updated_at: str,
        member_count: int | None = None,
    ) -> None:
        gid = str(guild_id or "").strip()
        if not gid or not _ISO_DAY.fullmatch(str(day or "")):
            raise ValueError("Invalid insights join parameters")
        count_val = _optional_non_negative_int(member_count)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO insights_daily (guild_id, day, joins, leaves, member_count, messages, updated_at)
                VALUES (?, ?, 1, 0, ?, 0, ?)
                ON CONFLICT(guild_id, day) DO UPDATE SET
                    joins = insights_daily.joins + 1,
                    member_count = COALESCE(excluded.member_count, insights_daily.member_count),
                    updated_at = excluded.updated_at
                """,
                (gid, day, count_val, str(updated_at)),
            )
            self._conn.commit()

    def record_insights_leave(
        self,
        guild_id: str,
        day: str,
        *,
        updated_at: str,
        member_count: int | None = None,
    ) -> None:
        gid = str(guild_id or "").strip()
        if not gid or not _ISO_DAY.fullmatch(str(day or "")):
            raise ValueError("Invalid insights leave parameters")
        count_val = _optional_non_negative_int(member_count)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO insights_daily (guild_id, day, joins, leaves, member_count, messages, updated_at)
                VALUES (?, ?, 0, 1, ?, 0, ?)
                ON CONFLICT(guild_id, day) DO UPDATE SET
                    leaves = insights_daily.leaves + 1,
                    member_count = COALESCE(excluded.member_count, insights_daily.member_count),
                    updated_at = excluded.updated_at
                """,
                (gid, day, count_val, str(updated_at)),
            )
            self._conn.commit()

    def record_insights_member_count(
        self,
        guild_id: str,
        day: str,
        member_count: int,
        *,
        updated_at: str,
    ) -> None:
        gid = str(guild_id or "").strip()
        count_val = _optional_non_negative_int(member_count)
        if not gid or count_val is None or not _ISO_DAY.fullmatch(str(day or "")):
            raise ValueError("Invalid insights member count parameters")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO insights_daily (guild_id, day, joins, leaves, member_count, messages, updated_at)
                VALUES (?, ?, 0, 0, ?, 0, ?)
                ON CONFLICT(guild_id, day) DO UPDATE SET
                    member_count = excluded.member_count,
                    updated_at = excluded.updated_at
                """,
                (gid, day, count_val, str(updated_at)),
            )
            self._conn.commit()

    def upsert_insights_channels(
        self,
        guild_id: str,
        channels: list[tuple[str, str]],
        *,
        updated_at: str,
    ) -> None:
        gid = str(guild_id or "").strip()
        if not gid or not channels:
            return
        rows = [
            (gid, str(cid).strip(), str(name).strip()[:80], str(updated_at))
            for cid, name in channels
            if str(cid or "").strip() and str(name or "").strip()
        ]
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO insights_channels (guild_id, channel_id, channel_name, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(guild_id, channel_id) DO UPDATE SET
                    channel_name = excluded.channel_name,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            self._conn.commit()

    def get_insights_meta(self, key: str) -> str | None:
        clean_key = str(key or "").strip()
        if not clean_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM insights_meta WHERE key = ?",
                (clean_key,),
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def set_insights_meta(self, key: str, value: str, updated_at: str) -> None:
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("insights_meta key must be non-empty")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO insights_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (clean_key, str(value), str(updated_at)),
            )
            self._conn.commit()

    def insights_daily_rows(self, guild_id: str, start_day: str, end_day: str) -> list[dict]:
        gid = str(guild_id or "").strip()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT day, joins, leaves, member_count, messages, updated_at
                FROM insights_daily
                WHERE guild_id = ? AND day >= ? AND day <= ?
                ORDER BY day ASC
                """,
                (gid, str(start_day), str(end_day)),
            ).fetchall()
        return [dict(row) for row in rows]

    def insights_latest_member_count(self, guild_id: str, up_to_day: str) -> int | None:
        gid = str(guild_id or "").strip()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT member_count
                FROM insights_daily
                WHERE guild_id = ? AND day <= ? AND member_count IS NOT NULL
                ORDER BY day DESC
                LIMIT 1
                """,
                (gid, str(up_to_day)),
            ).fetchone()
        return int(row["member_count"]) if row is not None and row["member_count"] is not None else None

    def insights_active_member_counts_by_day(
        self,
        guild_id: str,
        start_day: str,
        end_day: str,
    ) -> dict[str, int]:
        gid = str(guild_id or "").strip()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT day, COUNT(*) AS active_members
                FROM insights_active_members
                WHERE guild_id = ? AND day >= ? AND day <= ?
                GROUP BY day
                """,
                (gid, str(start_day), str(end_day)),
            ).fetchall()
        return {str(row["day"]): int(row["active_members"]) for row in rows}

    def insights_unique_active_members(
        self,
        guild_id: str,
        start_day: str,
        end_day: str,
    ) -> int:
        gid = str(guild_id or "").strip()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(DISTINCT member_hash) AS total
                FROM insights_active_members
                WHERE guild_id = ? AND day >= ? AND day <= ?
                """,
                (gid, str(start_day), str(end_day)),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def insights_top_channels(
        self,
        guild_id: str,
        start_day: str,
        end_day: str,
        *,
        limit: int = 10,
    ) -> list[dict]:
        gid = str(guild_id or "").strip()
        cap = max(1, min(int(limit), 50))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    d.channel_id AS channel_id,
                    COALESCE(c.channel_name, '') AS channel_name,
                    SUM(d.messages) AS messages
                FROM insights_channel_daily AS d
                LEFT JOIN insights_channels AS c
                    ON c.guild_id = d.guild_id AND c.channel_id = d.channel_id
                WHERE d.guild_id = ? AND d.day >= ? AND d.day <= ?
                GROUP BY d.channel_id, c.channel_name
                HAVING SUM(d.messages) > 0
                ORDER BY messages DESC, d.channel_id ASC
                LIMIT ?
                """,
                (gid, str(start_day), str(end_day), cap),
            ).fetchall()
        return [
            {
                "channel_id": str(row["channel_id"]),
                "channel_name": str(row["channel_name"] or ""),
                "messages": int(row["messages"]),
            }
            for row in rows
        ]

    def get_eval_response(self, key: str) -> dict | None:
        """Return a cached eval response dict for ``key``, or None if unseen."""
        clean_key = (key or "").strip()
        if not clean_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM eval_idempotency WHERE idempotency_key = ?",
                (clean_key,),
            ).fetchone()
        if row is None:
            return None
        try:
            decoded = json.loads(row["response_json"])
        except (TypeError, ValueError):
            return None
        return decoded if isinstance(decoded, dict) else None

    def save_eval_response(
        self,
        key: str,
        response: dict,
        created_at: str,
        *,
        max_entries: int = 2000,
    ) -> None:
        """Persist a completed eval response for idempotent retries, keeping the table bounded."""
        clean_key = (key or "").strip()
        if not clean_key or not isinstance(response, dict):
            return
        encoded = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO eval_idempotency (idempotency_key, response_json, created_at)
                VALUES (?, ?, ?)
                """,
                (clean_key, encoded, created_at),
            )
            if max_entries > 0:
                self._conn.execute(
                    """
                    DELETE FROM eval_idempotency
                    WHERE idempotency_key IN (
                        SELECT idempotency_key FROM eval_idempotency
                        ORDER BY created_at DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (int(max_entries),),
                )

    def count_live_lessons(self) -> int:
        """Count candidate + active lessons (retired rows are kept for rollback)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM lessons WHERE status IN ('candidate', 'active')"
            ).fetchone()
            return int(row["n"]) if row is not None else 0

    def create_lesson(
        self,
        *,
        lesson_id: str,
        scope: str,
        rule: str,
        evidence: list[dict],
        source_pr: str = "",
        path_glob: str = "",
        status: str = "candidate",
        created_at: str = "",
        version: int = 1,
        max_live_rows: int = 200,
    ) -> dict:
        """Insert a candidate (or explicitly specified) lesson row with hard size/cap checks."""
        clean_id = (lesson_id or "").strip()
        clean_scope = (scope or "").strip().lower()
        clean_rule = (rule or "").strip()
        clean_status = (status or "candidate").strip().lower()
        if not clean_id:
            raise ValueError("lesson_id is required")
        if clean_scope not in {"review", "support", "recheck", "planner"}:
            raise ValueError(f"invalid lesson scope: {scope!r}")
        if not clean_rule or len(clean_rule) > 300:
            raise ValueError("lesson rule must be 1..300 characters")
        if clean_status not in {"candidate", "active", "retired"}:
            raise ValueError(f"invalid lesson status: {status!r}")
        ts = (created_at or "").strip() or iso(datetime.now(UTC))
        ev_json = json.dumps(list(evidence or ()), ensure_ascii=False)
        with self._lock, self._conn:
            if clean_status in {"candidate", "active"} and max_live_rows > 0:
                existing = self._conn.execute(
                    "SELECT status FROM lessons WHERE id = ?",
                    (clean_id,),
                ).fetchone()
                is_new_live = existing is None or str(existing["status"]) not in {"candidate", "active"}
                if is_new_live:
                    count_row = self._conn.execute(
                        "SELECT COUNT(*) AS n FROM lessons WHERE status IN ('candidate', 'active')"
                    ).fetchone()
                    live_count = int(count_row["n"]) if count_row is not None else 0
                    if live_count >= max_live_rows:
                        raise ValueError(f"lesson live cap reached ({max_live_rows})")
            self._conn.execute(
                """
                INSERT INTO lessons (
                    id, scope, path_glob, rule, evidence, source_pr, status,
                    created_at, promoted_at, eval_baseline, eval_candidate, version,
                    retired_at, retired_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', '', '', ?, '', '')
                """,
                (
                    clean_id,
                    clean_scope,
                    (path_glob or "").strip(),
                    clean_rule,
                    ev_json,
                    (source_pr or "").strip(),
                    clean_status,
                    ts,
                    max(1, int(version)),
                ),
            )
        return self.get_lesson(clean_id) or {}

    def get_lesson(self, lesson_id: str) -> dict | None:
        clean_id = (lesson_id or "").strip()
        if not clean_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM lessons WHERE id = ?",
                (clean_id,),
            ).fetchone()
            return _lesson_dict(row) if row is not None else None

    def list_lessons(
        self,
        *,
        status: str | None = None,
        scope: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []
        if status:
            clauses.append("status = ?")
            params.append(status.strip().lower())
        if scope:
            clauses.append("scope = ?")
            params.append(scope.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM lessons {where} "
            "ORDER BY CASE WHEN promoted_at != '' THEN promoted_at ELSE created_at END DESC, created_at DESC "
            "LIMIT ?"
        )
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            return [_lesson_dict(row) for row in rows]

    def save_lesson_ab_results(
        self,
        lesson_id: str,
        *,
        eval_baseline: dict | str,
        eval_candidate: dict | str,
    ) -> dict | None:
        """Persist A/B eval results on a candidate lesson without changing its status."""
        clean_id = (lesson_id or "").strip()
        if not clean_id:
            return None
        base_str = eval_baseline if isinstance(eval_baseline, str) else json.dumps(eval_baseline, ensure_ascii=False)
        cand_str = eval_candidate if isinstance(eval_candidate, str) else json.dumps(eval_candidate, ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE lessons
                SET eval_baseline = ?,
                    eval_candidate = ?
                WHERE id = ? AND status = 'candidate'
                """,
                (base_str, cand_str, clean_id),
            )
        return self.get_lesson(clean_id)

    def promote_lesson(
        self,
        lesson_id: str,
        *,
        eval_baseline: dict | str,
        eval_candidate: dict | str,
        promoted_at: str = "",
    ) -> dict | None:
        clean_id = (lesson_id or "").strip()
        if not clean_id:
            return None
        ts = (promoted_at or "").strip() or iso(datetime.now(UTC))
        base_str = eval_baseline if isinstance(eval_baseline, str) else json.dumps(eval_baseline, ensure_ascii=False)
        cand_str = eval_candidate if isinstance(eval_candidate, str) else json.dumps(eval_candidate, ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE lessons
                SET status = 'active',
                    promoted_at = ?,
                    eval_baseline = ?,
                    eval_candidate = ?,
                    version = version + 1,
                    retired_at = '',
                    retired_reason = ''
                WHERE id = ?
                """,
                (ts, base_str, cand_str, clean_id),
            )
        return self.get_lesson(clean_id)

    def retire_lesson(
        self,
        lesson_id: str,
        *,
        reason: str = "",
        retired_at: str = "",
    ) -> dict | None:
        """Retire a lesson while keeping its row in SQLite for rollback and audit."""
        clean_id = (lesson_id or "").strip()
        if not clean_id:
            return None
        ts = (retired_at or "").strip() or iso(datetime.now(UTC))
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE lessons
                SET status = 'retired',
                    retired_at = ?,
                    retired_reason = ?
                WHERE id = ?
                """,
                (ts, (reason or "").strip()[:300], clean_id),
            )
        return self.get_lesson(clean_id)

    def rollback_lesson(self, lesson_id: str, *, reason: str = "rollback") -> dict | None:
        """Rollback an active lesson back to retired (or restore a retired lesson to candidate)."""
        row = self.get_lesson(lesson_id)
        if row is None:
            return None
        if row["status"] == "active":
            return self.retire_lesson(lesson_id, reason=reason)
        return row

    # -- Contributor identity, candidates, daily Discord activity, and metrics --

    _MAPPING_AUTHORITY = {
        "verified_oauth": 3,
        "manual": 2,
        "inferred": 1,
        "github_only": 0,
        "unmapped": 0,
    }

    @staticmethod
    def _canonical_contributor_key(
        *,
        github_id: int | None = None,
        github_login: str | None = None,
        discord_user_id: str | None = None,
    ) -> str:
        if isinstance(github_id, int) and not isinstance(github_id, bool) and github_id > 0:
            return f"gh:{github_id}"
        clean_login = (github_login or "").strip().lower()
        if clean_login:
            return f"gh_login:{clean_login}"
        clean_discord = str(discord_user_id or "").strip()
        if clean_discord:
            return f"discord:{clean_discord}"
        raise ValueError("Contributor requires github_id, github_login, or discord_user_id")

    @staticmethod
    def _decode_contributor(row: sqlite3.Row) -> dict:
        data = dict(row)
        try:
            raw_ev = json.loads(data.get("evidence_json") or "[]")
            evidence = raw_ev if isinstance(raw_ev, list) else []
        except ValueError:
            evidence = []
        raw_gh_id = data.get("github_id")
        gh_id = int(raw_gh_id) if isinstance(raw_gh_id, int) and raw_gh_id > 0 else None
        raw_login = data.get("github_login")
        gh_login = str(raw_login).strip() if isinstance(raw_login, str) and raw_login.strip() else None
        raw_did = data.get("discord_user_id")
        did = str(raw_did).strip() if isinstance(raw_did, str) and raw_did.strip() else None
        return {
            "contributor_key": str(data["contributor_key"]),
            "discord_user_id": did,
            "discord_username": str(data.get("discord_username") or ""),
            "discord_display_name": str(data.get("discord_display_name") or ""),
            "discord_left_server": bool(data.get("discord_left_server") or 0),
            "github_login": gh_login,
            "github_id": gh_id,
            "mapping_source": str(data.get("mapping_source") or "unmapped"),
            "confidence": float(data.get("confidence") or 0.0),
            "evidence": evidence,
            "is_maintainer_or_staff": bool(data.get("is_maintainer_or_staff") or 0),
            "first_seen": str(data.get("first_seen") or ""),
            "last_seen": str(data.get("last_seen") or ""),
            "updated_at": str(data.get("updated_at") or ""),
        }

    @staticmethod
    def _decode_candidate(row: sqlite3.Row) -> dict:
        data = dict(row)
        try:
            raw_ev = json.loads(data.get("evidence_json") or "[]")
            evidence = raw_ev if isinstance(raw_ev, list) else []
        except ValueError:
            evidence = []
        raw_gh_id = data.get("github_id")
        gh_id = int(raw_gh_id) if isinstance(raw_gh_id, int) and raw_gh_id > 0 else None
        return {
            "discord_user_id": str(data["discord_user_id"]),
            "github_login": str(data["github_login"]),
            "github_id": gh_id,
            "score": float(data.get("score") or 0.0),
            "status": str(data.get("status") or "pending"),
            "evidence": evidence,
            "discord_username": str(data.get("discord_username") or ""),
            "discord_display_name": str(data.get("discord_display_name") or ""),
            "discord_left_server": bool(data.get("discord_left_server") or 0),
            "updated_at": str(data.get("updated_at") or ""),
        }

    @staticmethod
    def _decode_contributor_metrics(row: sqlite3.Row) -> dict:
        data = dict(row)
        try:
            raw_roles = json.loads(data.get("earned_roles_json") or "[]")
            earned_roles = [str(r) for r in raw_roles if str(r).strip()] if isinstance(raw_roles, list) else []
        except ValueError:
            earned_roles = []
        return {
            "contributor_key": str(data["contributor_key"]),
            "repository": str(data["repository"]),
            "merged_prs": int(data.get("merged_prs") or 0),
            "open_prs": int(data.get("open_prs") or 0),
            "closed_unmerged_prs": int(data.get("closed_unmerged_prs") or 0),
            "issues_opened": int(data.get("issues_opened") or 0),
            "reviews_comments": int(data.get("reviews_comments") or 0),
            "first_contribution_at": str(data.get("first_contribution_at") or ""),
            "last_contribution_at": str(data.get("last_contribution_at") or ""),
            "contributions_30d": int(data.get("contributions_30d") or 0),
            "contributions_90d": int(data.get("contributions_90d") or 0),
            "discord_messages_30d": int(data.get("discord_messages_30d") or 0),
            "discord_messages_90d": int(data.get("discord_messages_90d") or 0),
            "discord_active_days_30d": int(data.get("discord_active_days_30d") or 0),
            "discord_active_days_90d": int(data.get("discord_active_days_90d") or 0),
            "aria_reviewed_prs": int(data.get("aria_reviewed_prs") or 0),
            "coauthored_prs": int(data.get("coauthored_prs") or 0),
            "merge_rate": float(data.get("merge_rate") or 0.0),
            "earned_roles": earned_roles,
            "activity_tier": str(data.get("activity_tier") or "new"),
            "refreshed_at": str(data.get("refreshed_at") or ""),
        }

    def _migrate_contributors_identity_v1(self) -> None:
        migration_name = "contributors_identity_v1"
        already = self._conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (migration_name,),
        ).fetchone()
        if already is not None:
            return
        now_ts = iso(datetime.now(UTC))
        for row in self._conn.execute(
            "SELECT discord_id, github_login, github_user_id, linked_at FROM github_links"
        ).fetchall():
            did = str(row["discord_id"] or "").strip()
            login = str(row["github_login"] or "").strip()
            gh_id = row["github_user_id"]
            linked_at = str(row["linked_at"] or now_ts)
            if not is_discord_id(did) or not login or not _LOGIN.fullmatch(login):
                continue
            self._upsert_contributor_locked(
                discord_user_id=did,
                github_login=login,
                github_id=int(gh_id) if isinstance(gh_id, int) and gh_id > 0 else None,
                mapping_source="verified_oauth",
                confidence=1.0,
                evidence=[{"signal": "verified_oauth", "score": 1.0, "migrated_from": "github_links"}],
                seen_at=linked_at,
                updated_at=linked_at,
            )
        for row in self._conn.execute(
            "SELECT github_login, github_user_id, discord_id, method, confidence, matched_at, evidence "
            "FROM github_discord_matches"
        ).fetchall():
            did = str(row["discord_id"] or "").strip()
            login = str(row["github_login"] or "").strip()
            gh_id = row["github_user_id"]
            method = str(row["method"] or "").strip().lower()
            conf = float(row["confidence"] or 0.0)
            matched_at = str(row["matched_at"] or now_ts)
            ev_text = str(row["evidence"] or "").strip()
            if not is_discord_id(did) or not login or not _LOGIN.fullmatch(login):
                continue
            if method in {"manual", "config"}:
                self._upsert_contributor_locked(
                    discord_user_id=did,
                    github_login=login,
                    github_id=int(gh_id) if isinstance(gh_id, int) and gh_id > 0 else None,
                    mapping_source="manual",
                    confidence=1.0,
                    evidence=[{
                        "signal": "manual_config_map",
                        "score": 1.0,
                        "detail": ev_text[:240],
                        "migrated_from": "github_discord_matches",
                    }],
                    seen_at=matched_at,
                    updated_at=matched_at,
                )
                continue
            ev_list = self._format_legacy_match_evidence(method, ev_text, conf)
            if not ev_list or self._positive_evidence_weight(ev_list) <= 0.0:
                continue
            self._upsert_contributor_locked(
                discord_user_id=did,
                github_login=login,
                github_id=int(gh_id) if isinstance(gh_id, int) and gh_id > 0 else None,
                mapping_source="inferred",
                confidence=max(0.0, min(1.0, conf)),
                evidence=ev_list,
                seen_at=matched_at,
                updated_at=matched_at,
            )
        known_authors = self._known_discord_author_ids_locked()
        non_user_ids = self._non_user_snowflake_ids_locked()
        for row in self._conn.execute(
            "SELECT discord_id, inferred_github_login, evidence_json, message_links_json, confidence, updated_at "
            "FROM member_identity_notes WHERE inferred_github_login IS NOT NULL AND inferred_github_login != ''"
        ).fetchall():
            did = str(row["discord_id"] or "").strip()
            login = str(row["inferred_github_login"] or "").strip()
            if not is_discord_id(did) or not login or not _LOGIN.fullmatch(login):
                continue
            if did in non_user_ids or did not in known_authors:
                continue
            existing = self._conn.execute(
                "SELECT mapping_source FROM contributors WHERE discord_user_id = ?",
                (did,),
            ).fetchone()
            if existing is not None and str(existing["mapping_source"] or "") in {"verified_oauth", "manual", "inferred"}:
                continue
            score = max(0.0, min(1.0, float(row["confidence"] or 0.0)))
            ev = self._parse_member_identity_note_evidence(
                row["evidence_json"],
                row["message_links_json"],
                score,
            )
            if score <= 0.0 or self._positive_evidence_weight(ev) <= 0.0:
                continue
            self._conn.execute(
                """
                INSERT INTO contributor_candidates (
                    discord_user_id, github_login_lower, github_login, github_id,
                    score, status, evidence_json, discord_username, discord_display_name, updated_at
                )
                VALUES (?, ?, ?, NULL, ?, 'pending', ?, '', '', ?)
                ON CONFLICT(discord_user_id, github_login_lower) DO NOTHING
                """,
                (did, login.lower(), login, score, json.dumps(ev), str(row["updated_at"] or now_ts)),
            )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (name, applied_at) VALUES (?, ?)",
            (migration_name, now_ts),
        )

    @staticmethod
    def _is_non_identity_evidence_item(item: object) -> bool:
        prefixes = ("code_topic:", "code_path:", "conflicting_github_claims:", "multi_author_poster:")
        if isinstance(item, str):
            low = item.strip().lower()
            return (not low) or low.startswith(prefixes)
        if not isinstance(item, dict):
            return True
        sig = str(item.get("signal") or "").strip().lower()
        if sig.startswith(prefixes) or sig in {"code_topic", "code_path", "note"}:
            return True
        snippet = str(item.get("snippet") or item.get("detail") or "").strip().lower()
        if snippet.startswith(prefixes):
            return True
        return False

    @classmethod
    def _positive_evidence_weight(cls, items: object) -> float:
        if not isinstance(items, (list, tuple)):
            return 0.0
        total = 0.0
        for item in items:
            if not isinstance(item, dict) or cls._is_non_identity_evidence_item(item):
                continue
            raw = item.get("score")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0.0:
                total += float(raw)
        return round(total, 4)

    @classmethod
    def _filter_evidence_rows(cls, items: object) -> list[dict]:
        if not isinstance(items, (list, tuple)):
            return []
        out: list[dict] = []
        for item in items[:30]:
            if not isinstance(item, dict) or cls._is_non_identity_evidence_item(item):
                continue
            raw = item.get("score")
            score = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0
            if abs(score) < 1e-6:
                continue
            out.append(item)
        return out

    @classmethod
    def _parse_member_identity_note_evidence(
        cls,
        raw_evidence_json: object,
        raw_links_json: object,
        note_confidence: float,
    ) -> list[dict]:
        """Convert legacy member_identity_notes entries into positive-weight DFS evidence, dropping topic notes."""
        try:
            raw_ev = json.loads(str(raw_evidence_json or "[]"))
        except ValueError:
            raw_ev = []
        try:
            raw_links = json.loads(str(raw_links_json or "[]"))
        except ValueError:
            raw_links = []
        links = [str(u).strip() for u in raw_links if isinstance(u, str) and str(u).strip()] if isinstance(raw_links, list) else []
        if not isinstance(raw_ev, list):
            return []

        prefix_map: tuple[tuple[str, str, float], ...] = (
            ("github_handle_claim:", "github_handle_claim", 0.85),
            ("github_profile_url:", "github_profile_url", 0.75),
            ("github_fork_url:", "github_fork_url", 0.75),
            ("pr_ownership:", "pr_ownership", 0.72),
            ("pr_link:", "pr_link", 0.35),
        )
        out: list[dict] = []
        for idx, entry in enumerate(raw_ev[:10]):
            if isinstance(entry, dict):
                if cls._is_non_identity_evidence_item(entry):
                    continue
                raw_score = entry.get("score")
                sc = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else 0.0
                if abs(sc) < 1e-6:
                    continue
                out.append(entry)
                continue
            text = str(entry or "").strip()
            low = text.lower()
            if not text or cls._is_non_identity_evidence_item(text):
                continue
            matched_signal = ""
            matched_score = 0.0
            for prefix, sig_name, default_weight in prefix_map:
                if low.startswith(prefix):
                    matched_signal = sig_name
                    matched_score = min(default_weight, max(0.15, float(note_confidence or default_weight)))
                    break
            if not matched_signal or matched_score <= 0.0:
                continue
            msg_url = links[idx] if idx < len(links) else (links[0] if links else "")
            out.append({
                "signal": matched_signal,
                "score": round(matched_score, 4),
                "depth": 2,
                "url": "",
                "message_url": msg_url,
                "snippet": text[:160],
                "modifiers": [],
            })
        return out

    def _non_user_snowflake_ids_locked(self) -> set[str]:
        """Collect Discord snowflakes known to be messages, channels, threads, or guilds — never user IDs."""
        non_users: set[str] = set()
        queries = (
            "SELECT channel_id, message_id, thread_id FROM review_threads",
            "SELECT channel_id, message_id FROM review_requests",
            "SELECT channel_id, last_message_id FROM review_cursors",
            "SELECT message_id FROM pr_link_posters",
            "SELECT last_message_id, last_seen_message_id FROM member_identity_notes",
            "SELECT guild_id, channel_id FROM insights_channel_daily",
            "SELECT guild_id, channel_id FROM insights_channels",
            "SELECT guild_id FROM insights_daily",
            "SELECT guild_id FROM contributor_discord_daily",
        )
        for sql in queries:
            try:
                for row in self._conn.execute(sql).fetchall():
                    for val in row:
                        s = str(val or "").strip()
                        if is_discord_id(s):
                            non_users.add(s)
            except sqlite3.OperationalError:
                continue
        return non_users

    def _known_discord_author_ids_locked(self) -> set[str]:
        """Collect Discord IDs proven to belong to real Discord users/authors in the DB."""
        known: set[str] = set()
        queries = (
            "SELECT discord_id FROM github_links",
            "SELECT discord_id FROM github_discord_matches",
            "SELECT discord_user_id FROM contributor_discord_daily",
            "SELECT discord_id FROM pr_link_posters",
            "SELECT discord_id FROM role_grants",
            "SELECT discord_id FROM contributor_role_snapshots WHERE discord_id != ''",
            (
                "SELECT discord_user_id FROM contributors "
                "WHERE discord_user_id IS NOT NULL AND ("
                "mapping_source IN ('verified_oauth', 'manual') "
                "OR discord_username != '' OR discord_display_name != '')"
            ),
        )
        for sql in queries:
            try:
                for row in self._conn.execute(sql).fetchall():
                    s = str(row[0] or "").strip()
                    if is_discord_id(s):
                        known.add(s)
            except sqlite3.OperationalError:
                continue
        return known - self._non_user_snowflake_ids_locked()

    def is_non_user_discord_id(self, discord_user_id: str) -> bool:
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            return True
        with self._lock:
            return uid in self._non_user_snowflake_ids_locked()

    def known_discord_author_ids(self) -> set[str]:
        with self._lock:
            return self._known_discord_author_ids_locked()

    def _migrate_contributors_identity_repair_v2(self) -> None:
        """One-time repair migration removing non-author IDs, topic notes, and zero-weight candidates.

        Preserves all ``verified_oauth`` and ``manual`` contributor mappings unconditionally.
        """
        migration_name = "contributors_identity_repair_v2"
        applied = self._conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (migration_name,),
        ).fetchone()
        if applied is not None:
            return

        now_ts = iso(datetime.now(UTC))
        non_user_ids = self._non_user_snowflake_ids_locked()
        known_authors = self._known_discord_author_ids_locked()

        # 1. Repair contributor_candidates: drop non-author IDs, topic notes, and zero-positive-weight rows.
        cand_rows = self._conn.execute(
            "SELECT discord_user_id, github_login_lower, score, evidence_json FROM contributor_candidates"
        ).fetchall()
        for row in cand_rows:
            uid = str(row["discord_user_id"] or "").strip()
            login_low = str(row["github_login_lower"] or "").strip().lower()
            score = float(row["score"] or 0.0)
            try:
                raw_ev = json.loads(row["evidence_json"] or "[]")
            except ValueError:
                raw_ev = []
            filtered_ev = self._filter_evidence_rows(raw_ev)
            pos_weight = self._positive_evidence_weight(filtered_ev)
            if (
                not is_discord_id(uid)
                or uid in non_user_ids
                or uid not in known_authors
                or score <= 0.0
                or pos_weight <= 0.0
            ):
                self._conn.execute(
                    "DELETE FROM contributor_candidates WHERE discord_user_id = ? AND github_login_lower = ?",
                    (uid, login_low),
                )
            elif len(filtered_ev) != (len(raw_ev) if isinstance(raw_ev, list) else 0):
                self._conn.execute(
                    "UPDATE contributor_candidates SET evidence_json = ?, updated_at = ? "
                    "WHERE discord_user_id = ? AND github_login_lower = ?",
                    (json.dumps(filtered_ev), now_ts, uid, login_low),
                )

        # 2. Repair contributors: keep verified_oauth & manual unconditionally; delete non-author
        #    inferred/unmapped rows and scrub topic/zero-weight evidence from inferred rows.
        confirmed_match_dids: set[str] = set()
        try:
            for mrow in self._conn.execute("SELECT discord_id FROM github_discord_matches").fetchall():
                d = str(mrow[0] or "").strip()
                if is_discord_id(d):
                    confirmed_match_dids.add(d)
        except sqlite3.OperationalError:
            pass

        contrib_rows = self._conn.execute(
            "SELECT contributor_key, discord_user_id, mapping_source, confidence, evidence_json "
            "FROM contributors WHERE discord_user_id IS NOT NULL"
        ).fetchall()
        for row in contrib_rows:
            src = str(row["mapping_source"] or "").strip().lower()
            if src in {"verified_oauth", "manual"}:
                continue
            ckey = str(row["contributor_key"])
            uid = str(row["discord_user_id"] or "").strip()
            if not is_discord_id(uid) or uid in non_user_ids or uid not in known_authors:
                self._conn.execute("DELETE FROM contributor_metrics WHERE contributor_key = ?", (ckey,))
                self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))
                continue
            if src == "inferred":
                try:
                    raw_ev = json.loads(row["evidence_json"] or "[]")
                except ValueError:
                    raw_ev = []
                filtered_ev = self._filter_evidence_rows(raw_ev)
                pos_weight = self._positive_evidence_weight(filtered_ev)
                # If an inferred row had ONLY topic/zero-weight evidence and no legacy confirmed match, clear it.
                if pos_weight <= 0.0 and raw_ev and uid not in confirmed_match_dids:
                    self._conn.execute("DELETE FROM contributor_metrics WHERE contributor_key = ?", (ckey,))
                    self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))
                elif len(filtered_ev) != (len(raw_ev) if isinstance(raw_ev, list) else 0) and filtered_ev:
                    self._conn.execute(
                        "UPDATE contributors SET evidence_json = ?, updated_at = ? WHERE contributor_key = ?",
                        (json.dumps(filtered_ev), now_ts, ckey),
                    )

        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (name, applied_at) VALUES (?, ?)",
            (migration_name, now_ts),
        )

    _DETERMINISTIC_LEGACY_METHODS: dict[str, str] = {
        "exact_login": "Legacy match: GitHub username matched Discord username",
        "exact_username": "Legacy match: GitHub username matched Discord username",
        "exact_handle": "Legacy match: GitHub username matched Discord handle",
        "bio_discord": "Legacy match: Discord handle listed in GitHub profile",
        "discord_id_in_profile": "Legacy match: Discord ID listed in GitHub profile",
        "pr_author_first_person": "Legacy match: shared a pull request they authored in Discord",
        "pr_link_poster": "Legacy match: posted a GitHub PR link in Discord",
        "profile_url": "Legacy match: pasted their GitHub profile URL in Discord",
        "github_profile_url": "Legacy match: pasted their GitHub profile URL in Discord",
        "self_claim": "Legacy match: stated their GitHub username in Discord",
        "self_handle_claim": "Legacy match: stated their GitHub username in Discord",
        "pr_ownership": "Legacy match: shared a pull request they authored in Discord",
    }

    @classmethod
    def _format_legacy_match_evidence(
        cls,
        method: str,
        ev_text: str,
        confidence: float,
    ) -> list[dict]:
        """Convert legacy ``github_discord_matches`` metadata into positive-weight plain-English evidence.

        Returns ``[]`` when there is no concrete positive evidence (e.g. empty
        evidence text paired with a generic/non-deterministic method like
        ``llm``/``fuzzy``/``inferred``, or topic-only notes like ``code_topic:``).
        """
        score = round(max(0.0, min(1.0, float(confidence or 0.0))), 4)
        if score <= 0.0:
            return []
        clean_method = (method or "").strip().lower()
        raw_text = (ev_text or "").strip()
        snippets: list[str] = []
        if raw_text:
            parsed: object = raw_text
            if raw_text.startswith("["):
                try:
                    parsed = json.loads(raw_text)
                except ValueError:
                    parsed = raw_text
            parts = parsed if isinstance(parsed, list) else [parsed]
            for part in parts:
                s = str(part or "").strip()
                if not s or cls._is_non_identity_evidence_item(s):
                    continue
                snippets.append(s)
        clean_snippet = "; ".join(snippets)[:200]
        if clean_method in cls._DETERMINISTIC_LEGACY_METHODS:
            desc = cls._DETERMINISTIC_LEGACY_METHODS[clean_method]
            return [{
                "signal": f"legacy:{clean_method}",
                "description": desc,
                "score": score,
                "depth": 0,
                "snippet": clean_snippet,
                "migrated_from": "github_discord_matches",
            }]
        if clean_snippet:
            label = clean_method.replace("_", " ") if clean_method and clean_method not in {"inferred", "legacy_match"} else ""
            desc = f"Legacy match ({label})" if label else "Legacy match carried over from prior GitHub-Discord matcher"
            return [{
                "signal": f"legacy:{clean_method}" if clean_method else "legacy_match",
                "description": desc,
                "score": score,
                "depth": 0,
                "snippet": clean_snippet,
                "migrated_from": "github_discord_matches",
            }]
        return []

    @staticmethod
    def _derive_tier_for_migration(
        *,
        merged_prs: int,
        open_prs: int,
        closed_unmerged_prs: int,
        issues_opened: int,
        reviews_comments: int,
        contributions_30d: int,
        contributions_90d: int,
        discord_active_days_30d: int,
        first_contribution_at: str,
        first_seen: str,
        last_seen: str,
        now: datetime,
    ) -> str:
        if (
            merged_prs >= 10
            or (merged_prs >= 5 and contributions_90d >= 3)
            or (merged_prs >= 3 and contributions_30d >= 5)
        ):
            return "core"
        total_gh = merged_prs + closed_unmerged_prs + issues_opened + reviews_comments
        if total_gh > 0 and contributions_90d == 0 and open_prs == 0 and discord_active_days_30d == 0:
            return "dormant"
        anchor_raw = first_contribution_at or first_seen
        is_recent_first = False
        if anchor_raw:
            try:
                is_recent_first = (now - parse_time(anchor_raw)) <= timedelta(days=30)
            except Exception:
                is_recent_first = False
        if (merged_prs + open_prs + issues_opened) <= 2 and is_recent_first:
            return "new"
        if contributions_90d >= 1 or open_prs >= 1 or discord_active_days_30d >= 2:
            return "active"
        if last_seen:
            try:
                if (now - parse_time(last_seen)) > timedelta(days=90):
                    return "dormant"
            except Exception:
                pass
        return "new"

    def _migrate_contributors_repair_v3(self) -> None:
        """One-time deploy repair for unexplained inferred rows and inconsistent 30d metrics/tiers.

        - Preserves all ``verified_oauth`` and ``manual`` rows unconditionally.
        - For ``inferred`` rows with zero positive evidence: recovers concrete legacy
          evidence from ``github_discord_matches`` in plain words if present, or
          removes the unexplained ``inferred`` mapping (converting GitHub PR authors
          to ``github_only`` and others to ``unmapped``).
        - Recomputes local 30d/90d GitHub & Discord metrics (counting uncovered
          ``insights_active_members`` days as at least 1 message) and reconciles
          ``activity_tier`` for all existing ``contributor_metrics`` rows.
        """
        migration_name = "contributors_repair_v3"
        applied = self._conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (migration_name,),
        ).fetchone()
        if applied is not None:
            return

        now = datetime.now(UTC)
        now_ts = iso(now)

        # Index legacy github_discord_matches for evidence recovery.
        gdm_by_login: dict[str, dict] = {}
        gdm_by_discord: dict[str, dict] = {}
        try:
            for mrow in self._conn.execute(
                "SELECT github_login, discord_id, method, confidence, evidence FROM github_discord_matches"
            ).fetchall():
                d = dict(mrow)
                gdm_by_login[str(d.get("github_login") or "").strip().lower()] = d
                did_key = str(d.get("discord_id") or "").strip()
                if did_key:
                    gdm_by_discord[did_key] = d
        except sqlite3.OperationalError:
            pass

        # 1. Repair inferred contributors with zero positive evidence (never touch verified_oauth/manual).
        inferred_rows = self._conn.execute(
            "SELECT * FROM contributors WHERE mapping_source = 'inferred'"
        ).fetchall()
        for row in inferred_rows:
            ckey = str(row["contributor_key"])
            did = str(row["discord_user_id"] or "").strip() or None
            gh_login = str(row["github_login"] or "").strip() or None
            gh_id = int(row["github_id"]) if isinstance(row["github_id"], int) and row["github_id"] > 0 else None
            conf = float(row["confidence"] or 0.0)
            try:
                raw_ev = json.loads(row["evidence_json"] or "[]")
            except ValueError:
                raw_ev = []
            filtered_ev = self._filter_evidence_rows(raw_ev)
            if self._positive_evidence_weight(filtered_ev) > 0.0:
                if len(filtered_ev) != (len(raw_ev) if isinstance(raw_ev, list) else 0):
                    self._conn.execute(
                        "UPDATE contributors SET evidence_json = ?, updated_at = ? WHERE contributor_key = ?",
                        (json.dumps(filtered_ev), now_ts, ckey),
                    )
                continue

            # Try to recover concrete legacy evidence from github_discord_matches or existing legacy dict.
            legacy_method = ""
            legacy_ev_text = ""
            gdm = (gdm_by_login.get(gh_login.lower()) if gh_login else None) or (
                gdm_by_discord.get(did) if did else None
            )
            if gdm is not None:
                legacy_method = str(gdm.get("method") or "").strip()
                legacy_ev_text = str(gdm.get("evidence") or "").strip()
            if not legacy_ev_text and isinstance(raw_ev, list):
                for item in raw_ev:
                    if isinstance(item, dict):
                        if not legacy_method:
                            legacy_method = str(item.get("signal") or "").strip()
                        det = str(item.get("detail") or item.get("snippet") or "").strip()
                        if det:
                            legacy_ev_text = det
                            break

            recovered_ev = self._format_legacy_match_evidence(legacy_method, legacy_ev_text, conf)
            if recovered_ev and self._positive_evidence_weight(recovered_ev) > 0.0:
                self._conn.execute(
                    "UPDATE contributors SET evidence_json = ?, updated_at = ? WHERE contributor_key = ?",
                    (json.dumps(recovered_ev), now_ts, ckey),
                )
                continue

            # No positive evidence exists -> enforce "no positive evidence means no inferred mapping".
            has_gh_activity = False
            if gh_login or gh_id:
                m_row = self._conn.execute(
                    "SELECT MAX(merged_prs) FROM contributor_metrics WHERE contributor_key = ?",
                    (ckey,),
                ).fetchone()
                if m_row is not None and int(m_row[0] or 0) > 0:
                    has_gh_activity = True
                elif gh_login:
                    p_row = self._conn.execute(
                        "SELECT 1 FROM merged_pull_requests WHERE lower(github_login) = ? LIMIT 1",
                        (gh_login.lower(),),
                    ).fetchone()
                    has_gh_activity = p_row is not None
            if has_gh_activity and gh_login:
                target_key = self._canonical_contributor_key(github_id=gh_id, github_login=gh_login)
                if target_key != ckey:
                    existing_target = self._conn.execute(
                        "SELECT 1 FROM contributors WHERE contributor_key = ?",
                        (target_key,),
                    ).fetchone()
                    if existing_target is not None:
                        self._rekey_contributor_metrics_locked(ckey, target_key)
                        self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))
                        continue
                    self._rekey_contributor_metrics_locked(ckey, target_key)
                    self._conn.execute(
                        """
                        UPDATE contributors
                        SET contributor_key = ?, discord_user_id = NULL, discord_username = '',
                            discord_display_name = '', discord_left_server = 0,
                            mapping_source = 'github_only', confidence = 1.0,
                            evidence_json = '[]', updated_at = ?
                        WHERE contributor_key = ?
                        """,
                        (target_key, now_ts, ckey),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE contributors
                        SET discord_user_id = NULL, discord_username = '',
                            discord_display_name = '', discord_left_server = 0,
                            mapping_source = 'github_only', confidence = 1.0,
                            evidence_json = '[]', updated_at = ?
                        WHERE contributor_key = ?
                        """,
                        (now_ts, ckey),
                    )
            elif did:
                target_key = f"discord:{did}"
                if target_key != ckey:
                    existing_target = self._conn.execute(
                        "SELECT 1 FROM contributors WHERE contributor_key = ?",
                        (target_key,),
                    ).fetchone()
                    if existing_target is not None:
                        self._rekey_contributor_metrics_locked(ckey, target_key)
                        self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))
                        continue
                    self._rekey_contributor_metrics_locked(ckey, target_key)
                    self._conn.execute(
                        """
                        UPDATE contributors
                        SET contributor_key = ?, github_login = NULL, github_id = NULL,
                            mapping_source = 'unmapped', confidence = 0.0,
                            evidence_json = '[]', updated_at = ?
                        WHERE contributor_key = ?
                        """,
                        (target_key, now_ts, ckey),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE contributors
                        SET github_login = NULL, github_id = NULL,
                            mapping_source = 'unmapped', confidence = 0.0,
                            evidence_json = '[]', updated_at = ?
                        WHERE contributor_key = ?
                        """,
                        (now_ts, ckey),
                    )
            else:
                self._conn.execute("DELETE FROM contributor_metrics WHERE contributor_key = ?", (ckey,))
                self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))

        # 2. Recompute local 30d/90d GitHub & Discord metrics and consistent tiers on deploy.
        guild_ids: list[str] = []
        for gsql in (
            "SELECT DISTINCT guild_id FROM insights_active_members",
            "SELECT DISTINCT guild_id FROM contributor_discord_daily",
        ):
            try:
                for grow in self._conn.execute(gsql).fetchall():
                    gval = str(grow[0] or "").strip()
                    if is_discord_id(gval) and gval not in guild_ids:
                        guild_ids.append(gval)
            except sqlite3.OperationalError:
                pass
        if not guild_ids:
            guild_ids = ["1123360753068540065"]

        cutoff_30 = now - timedelta(days=30)
        cutoff_90 = now - timedelta(days=90)
        end_day = now.date().isoformat()
        start_30 = (now.date() - timedelta(days=29)).isoformat()
        start_90 = (now.date() - timedelta(days=89)).isoformat()

        metric_rows = self._conn.execute(
            """
            SELECT m.*, c.discord_user_id, c.github_login, c.github_id, c.first_seen, c.last_seen
            FROM contributor_metrics m
            INNER JOIN contributors c ON c.contributor_key = m.contributor_key
            """
        ).fetchall()
        for mrow in metric_rows:
            ckey = str(mrow["contributor_key"])
            repo = str(mrow["repository"])
            did = str(mrow["discord_user_id"] or "").strip() or None
            gh_login = str(mrow["github_login"] or "").strip() or None
            gh_id = int(mrow["github_id"]) if isinstance(mrow["github_id"], int) and mrow["github_id"] > 0 else None

            local_pulls: list[dict] = []
            if gh_id:
                p_rows = self._conn.execute(
                    "SELECT number, merged_at FROM merged_pull_requests "
                    "WHERE lower(repository) = lower(?) AND (github_user_id = ? OR lower(github_login) = ?)",
                    (repo, gh_id, (gh_login or "").lower()),
                ).fetchall()
                c_rows = self._conn.execute(
                    "SELECT number, merged_at FROM pull_request_coauthors "
                    "WHERE lower(repository) = lower(?) AND (github_user_id = ? OR github_login_lower = ?)",
                    (repo, gh_id, (gh_login or "").lower()),
                ).fetchall()
                seen_nums: set[int] = set()
                for pr in (*p_rows, *c_rows):
                    num = int(pr["number"])
                    if num not in seen_nums:
                        seen_nums.add(num)
                        local_pulls.append({"number": num, "merged_at": str(pr["merged_at"] or "")})
            elif gh_login:
                p_rows = self._conn.execute(
                    "SELECT number, merged_at FROM merged_pull_requests "
                    "WHERE lower(repository) = lower(?) AND lower(github_login) = ?",
                    (repo, gh_login.lower()),
                ).fetchall()
                c_rows = self._conn.execute(
                    "SELECT number, merged_at FROM pull_request_coauthors "
                    "WHERE lower(repository) = lower(?) AND github_login_lower = ?",
                    (repo, gh_login.lower()),
                ).fetchall()
                seen_nums = set()
                for pr in (*p_rows, *c_rows):
                    num = int(pr["number"])
                    if num not in seen_nums:
                        seen_nums.add(num)
                        local_pulls.append({"number": num, "merged_at": str(pr["merged_at"] or "")})

            local_30 = 0
            local_90 = 0
            pull_ts: list[str] = []
            for p in local_pulls:
                ts_str = p["merged_at"].strip()
                if ts_str:
                    pull_ts.append(ts_str)
                    try:
                        dt = parse_time(ts_str)
                        if dt >= cutoff_90:
                            local_90 += 1
                            if dt >= cutoff_30:
                                local_30 += 1
                    except Exception:
                        pass

            merged_prs = max(int(mrow["merged_prs"] or 0), len(local_pulls))
            open_prs = int(mrow["open_prs"] or 0)
            closed_unmerged = int(mrow["closed_unmerged_prs"] or 0)
            issues_opened = int(mrow["issues_opened"] or 0)
            reviews_comments = int(mrow["reviews_comments"] or 0)
            first_c = min([t for t in (*pull_ts, str(mrow["first_contribution_at"] or "")) if t] or [""])
            last_c = max([t for t in (*pull_ts, str(mrow["last_contribution_at"] or "")) if t] or [""])
            total_gh = merged_prs + open_prs + closed_unmerged + issues_opened + reviews_comments
            c30 = max(int(mrow["contributions_30d"] or 0), local_30)
            c90 = max(int(mrow["contributions_90d"] or 0), local_90, c30)
            if last_c and total_gh > 0:
                try:
                    last_dt = parse_time(last_c)
                    if last_dt >= cutoff_30:
                        c30 = max(c30, 1)
                    if last_dt >= cutoff_90:
                        c90 = max(c90, 1)
                except Exception:
                    pass
            c90 = max(c90, c30)

            d_msgs_30 = int(mrow["discord_messages_30d"] or 0)
            d_msgs_90 = int(mrow["discord_messages_90d"] or 0)
            d_days_30 = int(mrow["discord_active_days_30d"] or 0)
            d_days_90 = int(mrow["discord_active_days_90d"] or 0)
            if did:
                daily_rows = self._conn.execute(
                    "SELECT day, SUM(messages) AS msgs FROM contributor_discord_daily "
                    "WHERE discord_user_id = ? AND day >= ? AND day <= ? GROUP BY day",
                    (did, start_90, end_day),
                ).fetchall()
                daily_days: set[str] = set()
                m30 = 0
                m90 = 0
                days30: set[str] = set()
                days90: set[str] = set()
                for drow in daily_rows:
                    day = str(drow["day"])
                    cnt = int(drow["msgs"] or 0)
                    if cnt > 0:
                        daily_days.add(day)
                        m90 += cnt
                        days90.add(day)
                        if day >= start_30:
                            m30 += cnt
                            days30.add(day)
                insight_days: set[str] = set()
                for gid in guild_ids:
                    mhash = hashlib.sha256(f"aria-insights:{gid}:{did}".encode()).hexdigest()[:32]
                    for irow in self._conn.execute(
                        "SELECT DISTINCT day FROM insights_active_members "
                        "WHERE guild_id = ? AND member_hash = ? AND day >= ? AND day <= ?",
                        (gid, mhash, start_90, end_day),
                    ).fetchall():
                        if irow["day"]:
                            insight_days.add(str(irow["day"]))
                for day in insight_days:
                    days90.add(day)
                    if day not in daily_days:
                        m90 += 1
                    if day >= start_30:
                        days30.add(day)
                        if day not in daily_days:
                            m30 += 1
                d_msgs_30 = max(m30, len(days30))
                d_msgs_90 = max(m90, len(days90), d_msgs_30)
                d_days_30 = len(days30)
                d_days_90 = len(days90)

            tier = self._derive_tier_for_migration(
                merged_prs=merged_prs,
                open_prs=open_prs,
                closed_unmerged_prs=closed_unmerged,
                issues_opened=issues_opened,
                reviews_comments=reviews_comments,
                contributions_30d=c30,
                contributions_90d=c90,
                discord_active_days_30d=d_days_30,
                first_contribution_at=first_c,
                first_seen=str(mrow["first_seen"] or ""),
                last_seen=str(mrow["last_seen"] or ""),
                now=now,
            )
            self._conn.execute(
                """
                UPDATE contributor_metrics
                SET merged_prs = ?, first_contribution_at = ?, last_contribution_at = ?,
                    contributions_30d = ?, contributions_90d = ?,
                    discord_messages_30d = ?, discord_messages_90d = ?,
                    discord_active_days_30d = ?, discord_active_days_90d = ?,
                    activity_tier = ?
                WHERE contributor_key = ? AND repository = ?
                """,
                (
                    merged_prs,
                    first_c,
                    last_c,
                    c30,
                    c90,
                    d_msgs_30,
                    d_msgs_90,
                    d_days_30,
                    d_days_90,
                    tier,
                    ckey,
                    repo,
                ),
            )

        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (name, applied_at) VALUES (?, ?)",
            (migration_name, now_ts),
        )

    def _contributor_pr_count_locked(
        self,
        github_login: str,
        repository: str | None = None,
        *,
        github_id: int | None = None,
        contributor_key: str | None = None,
    ) -> int:
        keys: set[str] = set()
        if contributor_key and contributor_key.strip():
            keys.add(contributor_key.strip())
        clean_login = (github_login or "").strip().lower()
        if clean_login:
            keys.add(f"gh_login:{clean_login}")
            for row in self._conn.execute(
                "SELECT contributor_key FROM contributors WHERE lower(github_login) = ?",
                (clean_login,),
            ).fetchall():
                keys.add(str(row["contributor_key"]))
        if isinstance(github_id, int) and not isinstance(github_id, bool) and github_id > 0:
            keys.add(f"gh:{github_id}")
            for row in self._conn.execute(
                "SELECT contributor_key FROM contributors WHERE github_id = ?",
                (github_id,),
            ).fetchall():
                keys.add(str(row["contributor_key"]))
        if not keys:
            return 0
        placeholders = ",".join("?" for _ in keys)
        params: list[object] = list(keys)
        if repository and repository.strip():
            row = self._conn.execute(
                f"SELECT COUNT(DISTINCT pr_number) FROM contributor_prs "
                f"WHERE lower(repository) = lower(?) AND contributor_key IN ({placeholders})",
                [repository.strip(), *params],
            ).fetchone()
        else:
            row = self._conn.execute(
                f"SELECT COUNT(DISTINCT repository || ':' || pr_number) FROM contributor_prs "
                f"WHERE contributor_key IN ({placeholders})",
                params,
            ).fetchone()
        return int(row[0] or 0) if row else 0

    def _purge_invalid_inferred_contributors_locked(
        self,
        *,
        maintainer_logins: tuple[str, ...] | frozenset[str] | set[str] = (),
        org_members: tuple[str, ...] | frozenset[str] | set[str] = (),
        repository: str | None = None,
        now: datetime | None = None,
    ) -> int:
        """Purge invalid ``inferred`` rows (staff or weak-evidence) while preserving GitHub-only rows & metrics.

        Never touches ``verified_oauth`` or ``manual`` rows.
        """
        from aria.engagement.identity_graph import inferred_mapping_violation_reason

        moment = now or datetime.now(UTC)
        now_ts = iso(moment)
        inferred_rows = self._conn.execute(
            "SELECT * FROM contributors WHERE mapping_source = 'inferred'"
        ).fetchall()

        purged = 0
        for row in inferred_rows:
            ckey = str(row["contributor_key"])
            did = str(row["discord_user_id"] or "").strip() or None
            gh_login = str(row["github_login"] or "").strip() or None
            raw_gh_id = row["github_id"]
            gh_id = int(raw_gh_id) if isinstance(raw_gh_id, int) and not isinstance(raw_gh_id, bool) and raw_gh_id > 0 else None
            d_uname = str(row["discord_username"] or "")
            d_dname = str(row["discord_display_name"] or "")
            d_left = int(row["discord_left_server"] or 0)
            first_seen = str(row["first_seen"] or now_ts)
            last_seen = str(row["last_seen"] or now_ts)
            conf = float(row["confidence"] or 0.0)
            ev_json = str(row["evidence_json"] or "[]")
            try:
                raw_ev = json.loads(ev_json)
            except ValueError:
                raw_ev = []

            is_staff_row = bool(row["is_maintainer_or_staff"] or 0)
            if not is_staff_row and gh_login:
                staff_hit = self._conn.execute(
                    "SELECT 1 FROM contributors WHERE lower(github_login) = ? AND is_maintainer_or_staff = 1 LIMIT 1",
                    (gh_login.lower(),),
                ).fetchone()
                is_staff_row = staff_hit is not None

            pr_count = (
                self._contributor_pr_count_locked(
                    gh_login or "",
                    repository,
                    github_id=gh_id,
                    contributor_key=ckey,
                )
                if (gh_login or gh_id)
                else 0
            )
            violation = inferred_mapping_violation_reason(
                raw_ev,
                github_login=gh_login or "",
                is_staff_flag=is_staff_row,
                pr_count=pr_count,
                maintainer_logins=maintainer_logins,
                org_members=org_members,
                store=None,
            )
            if violation is None:
                continue

            staff_flag = 1 if (is_staff_row or violation == "staff_login") else 0

            # Decide whether to preserve a GitHub-only row and its metrics/PRs/events.
            has_gh_records = False
            if gh_id is not None:
                has_gh_records = True
            elif gh_login:
                for sql, params in (
                    ("SELECT 1 FROM contributor_metrics WHERE contributor_key = ? LIMIT 1", (ckey,)),
                    ("SELECT 1 FROM contributor_prs WHERE contributor_key = ? LIMIT 1", (ckey,)),
                    ("SELECT 1 FROM contributor_github_events WHERE contributor_key = ? LIMIT 1", (ckey,)),
                    ("SELECT 1 FROM merged_pull_requests WHERE lower(github_login) = ? LIMIT 1", (gh_login.lower(),)),
                ):
                    if self._conn.execute(sql, params).fetchone() is not None:
                        has_gh_records = True
                        break

            if (gh_id is not None or gh_login) and has_gh_records:
                gh_key = self._canonical_contributor_key(github_id=gh_id, github_login=gh_login)
                if ckey == gh_key:
                    self._conn.execute(
                        """
                        UPDATE contributors
                        SET discord_user_id = NULL,
                            discord_username = '',
                            discord_display_name = '',
                            discord_left_server = 0,
                            mapping_source = 'github_only',
                            confidence = 1.0,
                            evidence_json = '[]',
                            is_maintainer_or_staff = CASE WHEN ? = 1 THEN 1 ELSE is_maintainer_or_staff END,
                            updated_at = ?
                        WHERE contributor_key = ?
                        """,
                        (staff_flag, now_ts, ckey),
                    )
                else:
                    existing_gh = self._conn.execute(
                        "SELECT 1 FROM contributors WHERE contributor_key = ?",
                        (gh_key,),
                    ).fetchone()
                    self._rekey_contributor_metrics_locked(ckey, gh_key)
                    self._rekey_contributor_prs_locked(ckey, gh_key)
                    self._rekey_contributor_github_events_locked(ckey, gh_key)
                    if existing_gh is not None:
                        self._conn.execute(
                            """
                            UPDATE contributors
                            SET is_maintainer_or_staff = CASE WHEN ? = 1 THEN 1 ELSE is_maintainer_or_staff END,
                                updated_at = ?
                            WHERE contributor_key = ?
                            """,
                            (staff_flag, now_ts, gh_key),
                        )
                        self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))
                    else:
                        self._conn.execute(
                            """
                            UPDATE contributors
                            SET contributor_key = ?,
                                discord_user_id = NULL,
                                discord_username = '',
                                discord_display_name = '',
                                discord_left_server = 0,
                                mapping_source = 'github_only',
                                confidence = 1.0,
                                evidence_json = '[]',
                                is_maintainer_or_staff = CASE WHEN ? = 1 THEN 1 ELSE is_maintainer_or_staff END,
                                updated_at = ?
                            WHERE contributor_key = ?
                            """,
                            (gh_key, staff_flag, now_ts, ckey),
                        )

                if did:
                    discord_key = f"discord:{did}"
                    self._conn.execute(
                        """
                        INSERT INTO contributors (
                            contributor_key, discord_user_id, discord_username, discord_display_name,
                            discord_left_server, github_login, github_id, mapping_source, confidence,
                            evidence_json, is_maintainer_or_staff, first_seen, last_seen, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, NULL, NULL, 'unmapped', 0.0, '[]', 0, ?, ?, ?)
                        ON CONFLICT(contributor_key) DO UPDATE SET
                            discord_user_id = excluded.discord_user_id,
                            discord_username = CASE WHEN excluded.discord_username != '' THEN excluded.discord_username ELSE contributors.discord_username END,
                            discord_display_name = CASE WHEN excluded.discord_display_name != '' THEN excluded.discord_display_name ELSE contributors.discord_display_name END,
                            discord_left_server = excluded.discord_left_server,
                            github_login = NULL,
                            github_id = NULL,
                            mapping_source = 'unmapped',
                            confidence = 0.0,
                            evidence_json = '[]',
                            updated_at = excluded.updated_at
                        """,
                        (discord_key, did, d_uname, d_dname, d_left, first_seen, last_seen, now_ts),
                    )
            elif did:
                discord_key = f"discord:{did}"
                if ckey != discord_key:
                    existing_dc = self._conn.execute(
                        "SELECT 1 FROM contributors WHERE contributor_key = ?",
                        (discord_key,),
                    ).fetchone()
                    if existing_dc is not None:
                        self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))
                        self._conn.execute(
                            """
                            UPDATE contributors
                            SET discord_username = CASE WHEN ? != '' THEN ? ELSE discord_username END,
                                discord_display_name = CASE WHEN ? != '' THEN ? ELSE discord_display_name END,
                                github_login = NULL,
                                github_id = NULL,
                                mapping_source = 'unmapped',
                                confidence = 0.0,
                                evidence_json = '[]',
                                is_maintainer_or_staff = 0,
                                updated_at = ?
                            WHERE contributor_key = ?
                            """,
                            (d_uname, d_uname, d_dname, d_dname, now_ts, discord_key),
                        )
                    else:
                        self._conn.execute(
                            """
                            UPDATE contributors
                            SET contributor_key = ?,
                                github_login = NULL,
                                github_id = NULL,
                                mapping_source = 'unmapped',
                                confidence = 0.0,
                                evidence_json = '[]',
                                is_maintainer_or_staff = 0,
                                updated_at = ?
                            WHERE contributor_key = ?
                            """,
                            (discord_key, now_ts, ckey),
                        )
                else:
                    self._conn.execute(
                        """
                        UPDATE contributors
                        SET github_login = NULL,
                            github_id = NULL,
                            mapping_source = 'unmapped',
                            confidence = 0.0,
                            evidence_json = '[]',
                            is_maintainer_or_staff = 0,
                            updated_at = ?
                        WHERE contributor_key = ?
                        """,
                        (now_ts, ckey),
                    )
            else:
                self._conn.execute("DELETE FROM contributor_metrics WHERE contributor_key = ?", (ckey,))
                self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (ckey,))

            # Mark the corresponding candidate rejected so future scans do not resurrect it.
            if did and gh_login:
                self._conn.execute(
                    """
                    INSERT INTO contributor_candidates (
                        discord_user_id, github_login_lower, github_login, github_id,
                        score, status, evidence_json, discord_username, discord_display_name,
                        discord_left_server, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'rejected', ?, ?, ?, ?, ?)
                    ON CONFLICT(discord_user_id, github_login_lower) DO UPDATE SET
                        status = 'rejected',
                        updated_at = excluded.updated_at
                    """,
                    (
                        did,
                        gh_login.lower(),
                        gh_login,
                        gh_id,
                        conf,
                        ev_json,
                        d_uname[:100],
                        d_dname[:100],
                        d_left,
                        now_ts,
                    ),
                )

            # Clear matching github_discord_matches, match_attempts, and member_identity_notes cache entries.
            if gh_login and did:
                self._conn.execute(
                    "DELETE FROM github_discord_matches WHERE lower(github_login) = ? AND discord_id = ?",
                    (gh_login.lower(), did),
                )
                self._conn.execute(
                    "DELETE FROM match_attempts WHERE lower(login) = ?",
                    (gh_login.lower(),),
                )
                self._conn.execute(
                    """
                    UPDATE member_identity_notes
                    SET inferred_github_login = NULL, confidence = 0.0, updated_at = ?
                    WHERE discord_id = ? AND lower(inferred_github_login) = ?
                    """,
                    (now_ts, did, gh_login.lower()),
                )
            elif gh_login:
                self._conn.execute(
                    "DELETE FROM github_discord_matches WHERE lower(github_login) = ?",
                    (gh_login.lower(),),
                )
                self._conn.execute(
                    "DELETE FROM match_attempts WHERE lower(login) = ?",
                    (gh_login.lower(),),
                )

            purged += 1

        return purged

    def purge_invalid_inferred_contributors(
        self,
        *,
        maintainer_logins: tuple[str, ...] | frozenset[str] | set[str] = (),
        org_members: tuple[str, ...] | frozenset[str] | set[str] = (),
        repository: str | None = None,
        now: datetime | None = None,
    ) -> int:
        """Purge invalid ``inferred`` mappings (staff or weak evidence) and return count purged."""
        with self._lock:
            purged = self._purge_invalid_inferred_contributors_locked(
                maintainer_logins=maintainer_logins,
                org_members=org_members,
                repository=repository,
                now=now,
            )
            self._conn.commit()
        return purged

    def _migrate_contributors_repair_v4_staff_weak(self) -> None:
        """One-time repair purging bad ``inferred`` staff and zero-overlap weak mappings."""
        migration_name = "contributors_repair_v4_staff_weak"
        applied = self._conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (migration_name,),
        ).fetchone()
        if applied is not None:
            return

        now = datetime.now(UTC)
        now_ts = iso(now)
        purged = self._purge_invalid_inferred_contributors_locked(
            maintainer_logins=(),
            org_members=(),
            repository=None,
            now=now,
        )
        logging.info(
            "Migration %s purged %d invalid inferred contributor mapping(s)",
            migration_name,
            purged,
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (name, applied_at) VALUES (?, ?)",
            (migration_name, now_ts),
        )

    def _migrate_contributors_part2_seed_prs_v1(self) -> None:
        """One-time migration seeding contributor_prs from existing merged_pull_requests & coauthors."""
        migration_name = "contributors_part2_seed_prs_v1"
        already = self._conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (migration_name,),
        ).fetchone()
        if already is not None:
            return
        now_ts = iso(datetime.now(UTC))

        def _resolve_key(gh_id: int | None, gh_login: str | None) -> str | None:
            if isinstance(gh_id, int) and gh_id > 0:
                row = self._conn.execute(
                    "SELECT contributor_key FROM contributors WHERE github_id = ?",
                    (gh_id,),
                ).fetchone()
                if row is not None:
                    return str(row["contributor_key"])
            if gh_login:
                row = self._conn.execute(
                    "SELECT contributor_key FROM contributors WHERE lower(github_login) = ?",
                    (gh_login.lower(),),
                ).fetchone()
                if row is not None:
                    return str(row["contributor_key"])
            if isinstance(gh_id, int) and gh_id > 0:
                return f"gh:{gh_id}"
            if gh_login:
                return f"gh_login:{gh_login.lower()}"
            return None

        for row in self._conn.execute(
            "SELECT repository, number, github_user_id, github_login, merged_at, title, is_coauthor "
            "FROM merged_pull_requests"
        ).fetchall():
            repo_raw = str(row["repository"] or "").strip()
            repo_key = repo_raw.lower()
            if not repo_key:
                continue
            pr_num = int(row["number"])
            gh_id = int(row["github_user_id"]) if isinstance(row["github_user_id"], int) and row["github_user_id"] > 0 else None
            gh_login = str(row["github_login"] or "").strip() or None
            ckey = _resolve_key(gh_id, gh_login)
            if not ckey:
                continue
            role = "coauthor" if int(row["is_coauthor"] or 0) else "author"
            merged_at = str(row["merged_at"] or "").strip()
            url = f"https://github.com/{repo_raw}/pull/{pr_num}"
            self._conn.execute(
                """
                INSERT INTO contributor_prs (
                    repository, pr_number, contributor_key, role, title, state, created_at, merged_at, url
                )
                VALUES (?, ?, ?, ?, ?, 'merged', ?, ?, ?)
                ON CONFLICT(repository, pr_number, contributor_key, role) DO NOTHING
                """,
                (repo_key, pr_num, ckey, role, str(row["title"] or ""), merged_at, merged_at, url),
            )

        for row in self._conn.execute(
            "SELECT repository, number, github_user_id, github_login, merged_at, title "
            "FROM pull_request_coauthors"
        ).fetchall():
            repo_raw = str(row["repository"] or "").strip()
            repo_key = repo_raw.lower()
            if not repo_key:
                continue
            pr_num = int(row["number"])
            gh_id = int(row["github_user_id"]) if isinstance(row["github_user_id"], int) and row["github_user_id"] > 0 else None
            gh_login = str(row["github_login"] or "").strip() or None
            ckey = _resolve_key(gh_id, gh_login)
            if not ckey:
                continue
            merged_at = str(row["merged_at"] or "").strip()
            url = f"https://github.com/{repo_raw}/pull/{pr_num}"
            self._conn.execute(
                """
                INSERT INTO contributor_prs (
                    repository, pr_number, contributor_key, role, title, state, created_at, merged_at, url
                )
                VALUES (?, ?, ?, 'coauthor', ?, 'merged', ?, ?, ?)
                ON CONFLICT(repository, pr_number, contributor_key, role) DO NOTHING
                """,
                (repo_key, pr_num, ckey, str(row["title"] or ""), merged_at, merged_at, url),
            )

        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (name, applied_at) VALUES (?, ?)",
            (migration_name, now_ts),
        )

    def _rekey_contributor_metrics_locked(self, old_key: str, new_key: str) -> None:
        if not old_key or not new_key or old_key == new_key:
            return
        rows = self._conn.execute(
            "SELECT * FROM contributor_metrics WHERE contributor_key = ?",
            (old_key,),
        ).fetchall()
        for row in rows:
            existing = self._conn.execute(
                "SELECT * FROM contributor_metrics WHERE contributor_key = ? AND repository = ?",
                (new_key, row["repository"]),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    "UPDATE contributor_metrics SET contributor_key = ? WHERE contributor_key = ? AND repository = ?",
                    (new_key, old_key, row["repository"]),
                )
            else:
                first_vals = [
                    str(v)
                    for v in (existing["first_contribution_at"], row["first_contribution_at"])
                    if str(v or "").strip()
                ]
                last_vals = [
                    str(v)
                    for v in (existing["last_contribution_at"], row["last_contribution_at"])
                    if str(v or "").strip()
                ]
                self._conn.execute(
                    """
                    UPDATE contributor_metrics
                    SET merged_prs = MAX(merged_prs, ?),
                        open_prs = MAX(open_prs, ?),
                        closed_unmerged_prs = MAX(closed_unmerged_prs, ?),
                        issues_opened = MAX(issues_opened, ?),
                        reviews_comments = MAX(reviews_comments, ?),
                        first_contribution_at = ?,
                        last_contribution_at = ?,
                        contributions_30d = MAX(contributions_30d, ?),
                        contributions_90d = MAX(contributions_90d, ?),
                        discord_messages_30d = MAX(discord_messages_30d, ?),
                        discord_messages_90d = MAX(discord_messages_90d, ?),
                        discord_active_days_30d = MAX(discord_active_days_30d, ?),
                        discord_active_days_90d = MAX(discord_active_days_90d, ?),
                        aria_reviewed_prs = MAX(aria_reviewed_prs, ?),
                        coauthored_prs = MAX(coauthored_prs, ?)
                    WHERE contributor_key = ? AND repository = ?
                    """,
                    (
                        int(row["merged_prs"] or 0),
                        int(row["open_prs"] or 0),
                        int(row["closed_unmerged_prs"] or 0),
                        int(row["issues_opened"] or 0),
                        int(row["reviews_comments"] or 0),
                        min(first_vals) if first_vals else "",
                        max(last_vals) if last_vals else "",
                        int(row["contributions_30d"] or 0),
                        int(row["contributions_90d"] or 0),
                        int(row["discord_messages_30d"] or 0),
                        int(row["discord_messages_90d"] or 0),
                        int(row["discord_active_days_30d"] or 0),
                        int(row["discord_active_days_90d"] or 0),
                        int(row["aria_reviewed_prs"] or 0),
                        int(row["coauthored_prs"] or 0),
                        new_key,
                        row["repository"],
                    ),
                )
                self._conn.execute(
                    "DELETE FROM contributor_metrics WHERE contributor_key = ? AND repository = ?",
                    (old_key, row["repository"]),
                )

    def _rekey_contributor_prs_locked(self, old_key: str, new_key: str) -> None:
        if not old_key or not new_key or old_key == new_key:
            return
        rows = self._conn.execute(
            "SELECT * FROM contributor_prs WHERE contributor_key = ?",
            (old_key,),
        ).fetchall()
        for row in rows:
            self._conn.execute(
                """
                INSERT INTO contributor_prs (
                    repository, pr_number, contributor_key, role, title, state, created_at, merged_at, url
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, pr_number, contributor_key, role) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE contributor_prs.title END,
                    state = CASE WHEN contributor_prs.state = 'merged' THEN 'merged' ELSE excluded.state END,
                    created_at = CASE WHEN excluded.created_at != '' AND (contributor_prs.created_at = '' OR excluded.created_at < contributor_prs.created_at) THEN excluded.created_at ELSE contributor_prs.created_at END,
                    merged_at = CASE WHEN excluded.merged_at != '' THEN excluded.merged_at ELSE contributor_prs.merged_at END,
                    url = CASE WHEN excluded.url != '' THEN excluded.url ELSE contributor_prs.url END
                """,
                (
                    row["repository"],
                    int(row["pr_number"]),
                    new_key,
                    row["role"],
                    row["title"],
                    row["state"],
                    row["created_at"],
                    row["merged_at"],
                    row["url"],
                ),
            )
            self._conn.execute(
                "DELETE FROM contributor_prs WHERE repository = ? AND pr_number = ? AND contributor_key = ? AND role = ?",
                (row["repository"], int(row["pr_number"]), old_key, row["role"]),
            )

    def _rekey_contributor_github_events_locked(self, old_key: str, new_key: str) -> None:
        if not old_key or not new_key or old_key == new_key:
            return
        rows = self._conn.execute(
            "SELECT * FROM contributor_github_events WHERE contributor_key = ?",
            (old_key,),
        ).fetchall()
        for row in rows:
            self._conn.execute(
                """
                INSERT INTO contributor_github_events (repository, event_type, item_key, contributor_key, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repository, event_type, item_key, contributor_key) DO NOTHING
                """,
                (row["repository"], row["event_type"], row["item_key"], new_key, row["created_at"]),
            )
            self._conn.execute(
                "DELETE FROM contributor_github_events WHERE repository = ? AND event_type = ? AND item_key = ? AND contributor_key = ?",
                (row["repository"], row["event_type"], row["item_key"], old_key),
            )

    def _upsert_contributor_locked(
        self,
        *,
        discord_user_id: str | None = None,
        discord_username: str = "",
        discord_display_name: str = "",
        discord_left_server: bool | None = None,
        github_login: str | None = None,
        github_id: int | None = None,
        mapping_source: str = "unmapped",
        confidence: float = 0.0,
        evidence: list[dict] | tuple[dict, ...] | list[str] = (),
        is_maintainer_or_staff: bool | None = None,
        seen_at: str = "",
        updated_at: str = "",
    ) -> dict:
        did = str(discord_user_id).strip() if discord_user_id is not None and str(discord_user_id).strip() else None
        if did is not None and not is_discord_id(did):
            raise ValueError("Invalid Discord user ID")
        if did is not None and did in self._non_user_snowflake_ids_locked():
            raise ValueError("Discord ID belongs to a message, channel, thread, or guild — not a user")
        gh_login = str(github_login).strip() if github_login is not None and str(github_login).strip() else None
        if gh_login is not None and not _LOGIN.fullmatch(gh_login):
            raise ValueError("Invalid GitHub login")
        gh_id: int | None = None
        if github_id is not None:
            if isinstance(github_id, bool) or not isinstance(github_id, int) or github_id <= 0:
                raise ValueError("Invalid GitHub user ID")
            gh_id = github_id
        source = (mapping_source or "unmapped").strip().lower()
        if source not in self._MAPPING_AUTHORITY:
            raise ValueError(f"Unsupported mapping_source: {mapping_source}")
        now_ts = (updated_at or "").strip() or iso(datetime.now(UTC))
        seen_ts = (seen_at or "").strip() or now_ts
        conf = max(0.0, min(1.0, float(confidence)))
        if source in {"verified_oauth", "manual"}:
            conf = 1.0
        uname = str(discord_username or "").strip()[:100]
        dname = str(discord_display_name or "").strip()[:100]
        ev_list = list(evidence)[:30] if isinstance(evidence, (list, tuple)) else []
        # Consistently enforce: no positive evidence means no inferred mapping (keep verified_oauth & manual).
        if source == "inferred":
            filtered_ev = self._filter_evidence_rows(ev_list)
            if self._positive_evidence_weight(filtered_ev) <= 0.0:
                ev_list = []
                if did is None and gh_login is not None:
                    source = "github_only"
                    conf = 1.0
                else:
                    source = "unmapped"
                    conf = 0.0
                    gh_login = None
                    gh_id = None
            else:
                ev_list = filtered_ev

        existing_by_discord = (
            self._conn.execute("SELECT * FROM contributors WHERE discord_user_id = ?", (did,)).fetchone()
            if did is not None
            else None
        )
        existing_by_gh_id = (
            self._conn.execute("SELECT * FROM contributors WHERE github_id = ?", (gh_id,)).fetchone()
            if gh_id is not None
            else None
        )
        existing_by_login = (
            self._conn.execute(
                "SELECT * FROM contributors WHERE lower(github_login) = ?",
                (gh_login.lower(),),
            ).fetchone()
            if gh_login is not None
            else None
        )

        # Enforce precedence: never overwrite or downgrade a higher-authority mapping.
        incoming_rank = self._MAPPING_AUTHORITY[source]
        if existing_by_discord is not None:
            cur_source = str(existing_by_discord["mapping_source"] or "unmapped")
            cur_rank = self._MAPPING_AUTHORITY.get(cur_source, 0)
            if cur_rank > incoming_rank:
                # Preserve existing verified/manual mapping; only refresh Discord profile metadata & timestamps.
                new_uname = uname or str(existing_by_discord["discord_username"] or "")
                new_dname = dname or str(existing_by_discord["discord_display_name"] or "")
                new_left = (
                    int(bool(discord_left_server))
                    if discord_left_server is not None
                    else int(existing_by_discord["discord_left_server"] or 0)
                )
                first_seen = min(
                    [t for t in (str(existing_by_discord["first_seen"] or ""), seen_ts) if t]
                )
                last_seen = max(
                    [t for t in (str(existing_by_discord["last_seen"] or ""), seen_ts) if t]
                )
                self._conn.execute(
                    """
                    UPDATE contributors
                    SET discord_username = ?, discord_display_name = ?, discord_left_server = ?,
                        first_seen = ?, last_seen = ?, updated_at = ?
                    WHERE contributor_key = ?
                    """,
                    (
                        new_uname,
                        new_dname,
                        new_left,
                        first_seen,
                        last_seen,
                        now_ts,
                        existing_by_discord["contributor_key"],
                    ),
                )
                refreshed = self._conn.execute(
                    "SELECT * FROM contributors WHERE contributor_key = ?",
                    (existing_by_discord["contributor_key"],),
                ).fetchone()
                return self._decode_contributor(refreshed)

        # Also protect an existing GitHub row owned by a DIFFERENT Discord user with higher/equal authority.
        gh_row = existing_by_gh_id or existing_by_login
        if gh_row is not None and did is not None:
            other_did = str(gh_row["discord_user_id"] or "").strip()
            if other_did and other_did != did:
                other_rank = self._MAPPING_AUTHORITY.get(str(gh_row["mapping_source"] or "unmapped"), 0)
                if other_rank >= incoming_rank and incoming_rank < 3:
                    # Do not steal a GitHub identity from another Discord user unless verified_oauth overrides.
                    if existing_by_discord is not None:
                        return self._decode_contributor(existing_by_discord)
                    return self._upsert_contributor_locked(
                        discord_user_id=did,
                        discord_username=uname,
                        discord_display_name=dname,
                        github_login=None,
                        github_id=None,
                        mapping_source="unmapped",
                        confidence=0.0,
                        evidence=[],
                        seen_at=seen_ts,
                        updated_at=now_ts,
                    )
                # verified_oauth (or higher authority) takes over the GitHub identity; unlink old row.
                self._conn.execute(
                    """
                    UPDATE contributors
                    SET github_login = NULL, github_id = NULL, mapping_source = 'unmapped',
                        confidence = 0.0, evidence_json = '[]', updated_at = ?
                    WHERE contributor_key = ?
                    """,
                    (now_ts, gh_row["contributor_key"]),
                )
                gh_row = None

        # Merge rows when a Discord-only row and a GitHub-only row both exist for the same contributor.
        primary_row = existing_by_discord or gh_row
        merged_gh_id = gh_id or (
            int(primary_row["github_id"])
            if primary_row is not None and isinstance(primary_row["github_id"], int) and primary_row["github_id"] > 0
            else (int(gh_row["github_id"]) if gh_row is not None and isinstance(gh_row["github_id"], int) and gh_row["github_id"] > 0 else None)
        )
        merged_gh_login = gh_login or (
            str(primary_row["github_login"]).strip()
            if primary_row is not None and primary_row["github_login"]
            else (str(gh_row["github_login"]).strip() if gh_row is not None and gh_row["github_login"] else None)
        )
        merged_did = did or (
            str(primary_row["discord_user_id"]).strip()
            if primary_row is not None and primary_row["discord_user_id"]
            else None
        )
        merged_uname = uname or (
            str(existing_by_discord["discord_username"] or "") if existing_by_discord is not None else (
                str(primary_row["discord_username"] or "") if primary_row is not None else ""
            )
        )
        merged_dname = dname or (
            str(existing_by_discord["discord_display_name"] or "") if existing_by_discord is not None else (
                str(primary_row["discord_display_name"] or "") if primary_row is not None else ""
            )
        )

        # Preserve existing higher-authority mapping (e.g. verified_oauth/manual/inferred)
        # if incoming call is only refreshing Discord presence (unmapped) or GitHub crawl metadata (github_only).
        final_source = source
        final_conf = conf
        final_ev_json = json.dumps(ev_list)
        if primary_row is not None:
            primary_source = str(primary_row["mapping_source"] or "unmapped")
            primary_rank = self._MAPPING_AUTHORITY.get(primary_source, 0)
            if primary_rank > incoming_rank or (source == "unmapped" and primary_source != "unmapped"):
                final_source = primary_source
                final_conf = float(primary_row["confidence"] or 0.0)
                final_ev_json = str(primary_row["evidence_json"] or "[]")

        first_candidates = [seen_ts]
        last_candidates = [seen_ts]
        for r in (existing_by_discord, existing_by_gh_id, existing_by_login):
            if r is not None:
                if r["first_seen"]:
                    first_candidates.append(str(r["first_seen"]))
                if r["last_seen"]:
                    last_candidates.append(str(r["last_seen"]))
        first_seen = min(first_candidates)
        last_seen = max(last_candidates)

        new_key = self._canonical_contributor_key(
            github_id=merged_gh_id,
            github_login=merged_gh_login,
            discord_user_id=merged_did,
        )

        old_keys = {
            str(r["contributor_key"])
            for r in (existing_by_discord, existing_by_gh_id, existing_by_login)
            if r is not None and str(r["contributor_key"]) != new_key
        }
        # Delete old superseded rows after moving their metrics, PRs, and GitHub events to new_key.
        for old_key in old_keys:
            self._rekey_contributor_metrics_locked(old_key, new_key)
            self._rekey_contributor_prs_locked(old_key, new_key)
            self._rekey_contributor_github_events_locked(old_key, new_key)
            self._conn.execute("DELETE FROM contributors WHERE contributor_key = ?", (old_key,))

        merged_left = (
            int(bool(discord_left_server))
            if discord_left_server is not None
            else (
                int(existing_by_discord["discord_left_server"] or 0)
                if existing_by_discord is not None
                else (int(primary_row["discord_left_server"] or 0) if primary_row is not None else 0)
            )
        )
        existing_staff = any(
            int(r["is_maintainer_or_staff"] or 0)
            for r in (existing_by_discord, existing_by_gh_id, existing_by_login)
            if r is not None and "is_maintainer_or_staff" in r.keys()
        )
        merged_staff = (
            1
            if (is_maintainer_or_staff is True or (is_maintainer_or_staff is None and existing_staff))
            else 0
        )

        self._conn.execute(
            """
            INSERT INTO contributors (
                contributor_key, discord_user_id, discord_username, discord_display_name,
                discord_left_server, github_login, github_id, mapping_source, confidence, evidence_json,
                is_maintainer_or_staff, first_seen, last_seen, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(contributor_key) DO UPDATE SET
                discord_user_id = COALESCE(excluded.discord_user_id, contributors.discord_user_id),
                discord_username = CASE WHEN excluded.discord_username != '' THEN excluded.discord_username ELSE contributors.discord_username END,
                discord_display_name = CASE WHEN excluded.discord_display_name != '' THEN excluded.discord_display_name ELSE contributors.discord_display_name END,
                discord_left_server = excluded.discord_left_server,
                github_login = COALESCE(excluded.github_login, contributors.github_login),
                github_id = COALESCE(excluded.github_id, contributors.github_id),
                mapping_source = excluded.mapping_source,
                confidence = excluded.confidence,
                evidence_json = excluded.evidence_json,
                is_maintainer_or_staff = CASE WHEN excluded.is_maintainer_or_staff = 1 THEN 1 ELSE contributors.is_maintainer_or_staff END,
                first_seen = CASE WHEN excluded.first_seen < contributors.first_seen THEN excluded.first_seen ELSE contributors.first_seen END,
                last_seen = CASE WHEN excluded.last_seen > contributors.last_seen THEN excluded.last_seen ELSE contributors.last_seen END,
                updated_at = excluded.updated_at
            """,
            (
                new_key,
                merged_did,
                merged_uname,
                merged_dname,
                merged_left,
                merged_gh_login,
                merged_gh_id,
                final_source,
                final_conf,
                final_ev_json,
                merged_staff,
                first_seen,
                last_seen,
                now_ts,
            ),
        )
        # Keep candidate statuses coherent when a verified/manual/inferred mapping is accepted.
        if merged_did is not None and merged_gh_login is not None and final_source in {"verified_oauth", "manual", "inferred"}:
            self._conn.execute(
                """
                UPDATE contributor_candidates
                SET status = CASE WHEN github_login_lower = ? THEN 'accepted' ELSE 'superseded' END,
                    updated_at = ?
                WHERE discord_user_id = ? AND status = 'pending'
                """,
                (merged_gh_login.lower(), now_ts, merged_did),
            )
        saved = self._conn.execute(
            "SELECT * FROM contributors WHERE contributor_key = ?",
            (new_key,),
        ).fetchone()
        return self._decode_contributor(saved)

    def upsert_contributor_identity(
        self,
        *,
        discord_user_id: str | None = None,
        discord_username: str = "",
        discord_display_name: str = "",
        discord_left_server: bool | None = None,
        github_login: str | None = None,
        github_id: int | None = None,
        mapping_source: str = "unmapped",
        confidence: float = 0.0,
        evidence: list[dict] | tuple[dict, ...] | list[str] = (),
        is_maintainer_or_staff: bool | None = None,
        seen_at: str = "",
        updated_at: str = "",
    ) -> dict:
        """Create or update a contributor identity while enforcing verified_oauth > manual > inferred."""
        with self._lock:
            result = self._upsert_contributor_locked(
                discord_user_id=discord_user_id,
                discord_username=discord_username,
                discord_display_name=discord_display_name,
                discord_left_server=discord_left_server,
                github_login=github_login,
                github_id=github_id,
                mapping_source=mapping_source,
                confidence=confidence,
                evidence=evidence,
                is_maintainer_or_staff=is_maintainer_or_staff,
                seen_at=seen_at,
                updated_at=updated_at,
            )
            self._conn.commit()
            return result

    def update_contributor_discord_profile(
        self,
        discord_user_id: str,
        *,
        username: str = "",
        display_name: str = "",
        left_server: bool = False,
        updated_at: str = "",
    ) -> bool:
        """Store resolved Discord username/display_name/left_server across contributors and candidates."""
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            return False
        uname = str(username or "").strip()[:100]
        dname = str(display_name or "").strip()[:100]
        left_flag = 1 if left_server else 0
        ts = (updated_at or "").strip() or iso(datetime.now(UTC))
        with self._lock:
            cur1 = self._conn.execute(
                """
                UPDATE contributors
                SET discord_username = CASE WHEN ? != '' THEN ? ELSE discord_username END,
                    discord_display_name = CASE WHEN ? != '' THEN ? ELSE discord_display_name END,
                    discord_left_server = ?,
                    updated_at = ?
                WHERE discord_user_id = ?
                """,
                (uname, uname, dname, dname, left_flag, ts, uid),
            )
            cur2 = self._conn.execute(
                """
                UPDATE contributor_candidates
                SET discord_username = CASE WHEN ? != '' THEN ? ELSE discord_username END,
                    discord_display_name = CASE WHEN ? != '' THEN ? ELSE discord_display_name END,
                    discord_left_server = ?,
                    updated_at = ?
                WHERE discord_user_id = ?
                """,
                (uname, uname, dname, dname, left_flag, ts, uid),
            )
            self._conn.commit()
            return (cur1.rowcount or 0) > 0 or (cur2.rowcount or 0) > 0

    def list_discord_ids_missing_names(self, *, limit: int = 100) -> list[str]:
        """Return distinct real Discord user IDs missing both username and display name."""
        bounded = max(1, min(int(limit), 500))
        with self._lock:
            non_users = self._non_user_snowflake_ids_locked()
            rows = self._conn.execute(
                """
                SELECT discord_user_id FROM (
                    SELECT discord_user_id, updated_at FROM contributors
                    WHERE discord_user_id IS NOT NULL
                      AND discord_username = ''
                      AND discord_display_name = ''
                    UNION
                    SELECT discord_user_id, updated_at FROM contributor_candidates
                    WHERE status = 'pending'
                      AND discord_username = ''
                      AND discord_display_name = ''
                )
                GROUP BY discord_user_id
                ORDER BY MAX(updated_at) DESC
                LIMIT ?
                """,
                (bounded * 2,),
            ).fetchall()
        out: list[str] = []
        for row in rows:
            uid = str(row["discord_user_id"] or "").strip()
            if is_discord_id(uid) and uid not in non_users:
                out.append(uid)
                if len(out) >= bounded:
                    break
        return out

    def list_contributors_for_refresh(
        self,
        *,
        repository: str,
        limit: int = 200,
    ) -> list[dict]:
        """Return contributors prioritized by missing/oldest metrics ``refreshed_at`` so none starve."""
        bounded = max(1, min(int(limit), 2000))
        repo_key = (repository or "").strip().lower()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.*
                FROM contributors c
                LEFT JOIN contributor_metrics m
                    ON m.contributor_key = c.contributor_key AND lower(m.repository) = ?
                ORDER BY CASE WHEN m.refreshed_at IS NULL OR m.refreshed_at = '' THEN 0 ELSE 1 END ASC,
                         COALESCE(m.refreshed_at, '') ASC,
                         COALESCE(m.merged_prs, 0) DESC,
                         c.last_seen DESC
                LIMIT ?
                """,
                (repo_key, bounded),
            ).fetchall()
        return [self._decode_contributor(r) for r in rows]

    def record_contributor_discord_activity(
        self,
        guild_id: str,
        discord_user_id: str,
        *,
        day: str,
        username: str = "",
        display_name: str = "",
        seen_at: str = "",
    ) -> None:
        """Increment a Discord user's daily message counter and upsert their Discord presence."""
        gid = str(guild_id or "").strip()
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(gid) or not is_discord_id(uid) or uid == gid or not _ISO_DAY.fullmatch(day):
            return
        ts = (seen_at or "").strip() or iso(datetime.now(UTC))
        with self._lock:
            if uid in self._non_user_snowflake_ids_locked():
                return
            self._conn.execute(
                """
                INSERT INTO contributor_discord_daily (guild_id, discord_user_id, day, messages)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(guild_id, discord_user_id, day) DO UPDATE SET
                    messages = contributor_discord_daily.messages + 1
                """,
                (gid, uid, day),
            )
            self._upsert_contributor_locked(
                discord_user_id=uid,
                discord_username=username,
                discord_display_name=display_name,
                mapping_source="unmapped",
                confidence=0.0,
                seen_at=ts,
                updated_at=ts,
            )
            self._conn.commit()

    def get_contributor(self, contributor_key: str) -> dict | None:
        key = (contributor_key or "").strip()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE contributor_key = ?",
                (key,),
            ).fetchone()
        return self._decode_contributor(row) if row else None

    def get_contributor_by_discord(self, discord_user_id: str) -> dict | None:
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE discord_user_id = ?",
                (uid,),
            ).fetchone()
        return self._decode_contributor(row) if row else None

    def get_contributor_by_github_login(self, github_login: str) -> dict | None:
        login = (github_login or "").strip().lower()
        if not login:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE lower(github_login) = ?",
                (login,),
            ).fetchone()
        return self._decode_contributor(row) if row else None

    def get_contributor_by_github_id(self, github_id: int) -> dict | None:
        if isinstance(github_id, bool) or not isinstance(github_id, int) or github_id <= 0:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE github_id = ?",
                (github_id,),
            ).fetchone()
        return self._decode_contributor(row) if row else None

    def lookup_contributor(self, query: str) -> dict | None:
        """Look up a contributor by Discord ID, mention (<@id>), GitHub login, Discord username, or key."""
        raw = (query or "").strip()
        if not raw:
            return None
        mention = re.fullmatch(r"<@!?([1-9][0-9]{0,19})>", raw)
        if mention:
            raw = mention.group(1)
        if raw.startswith("@"):
            raw = raw[1:].strip()
        if not raw:
            return None
        with self._lock:
            if is_discord_id(raw):
                row = self._conn.execute(
                    "SELECT * FROM contributors WHERE discord_user_id = ?",
                    (raw,),
                ).fetchone()
                if row:
                    return self._decode_contributor(row)
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE contributor_key = ?",
                (raw,),
            ).fetchone()
            if row:
                return self._decode_contributor(row)
            lowered = raw.lower()
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE lower(github_login) = ?",
                (lowered,),
            ).fetchone()
            if row:
                return self._decode_contributor(row)
            row = self._conn.execute(
                "SELECT * FROM contributors WHERE lower(discord_username) = ? OR lower(discord_display_name) = ? LIMIT 1",
                (lowered, lowered),
            ).fetchone()
            if row:
                return self._decode_contributor(row)
        return None

    def list_contributors(
        self,
        *,
        repository: str | None = None,
        limit: int = 1000,
    ) -> list[dict]:
        """Return contributors with optional LEFT JOINed metrics for ``repository``."""
        bounded = max(1, min(int(limit), 5000))
        repo_key = (repository or "").strip().lower()
        with self._lock:
            if repo_key:
                rows = self._conn.execute(
                    """
                    SELECT c.*,
                           m.repository AS m_repository,
                           m.merged_prs AS m_merged_prs,
                           m.open_prs AS m_open_prs,
                           m.closed_unmerged_prs AS m_closed_unmerged_prs,
                           m.issues_opened AS m_issues_opened,
                           m.reviews_comments AS m_reviews_comments,
                           m.first_contribution_at AS m_first_contribution_at,
                           m.last_contribution_at AS m_last_contribution_at,
                           m.contributions_30d AS m_contributions_30d,
                           m.contributions_90d AS m_contributions_90d,
                           m.discord_messages_30d AS m_discord_messages_30d,
                           m.discord_messages_90d AS m_discord_messages_90d,
                           m.discord_active_days_30d AS m_discord_active_days_30d,
                           m.discord_active_days_90d AS m_discord_active_days_90d,
                           m.aria_reviewed_prs AS m_aria_reviewed_prs,
                           m.coauthored_prs AS m_coauthored_prs,
                           m.merge_rate AS m_merge_rate,
                           m.earned_roles_json AS m_earned_roles_json,
                           m.activity_tier AS m_activity_tier,
                           m.refreshed_at AS m_refreshed_at
                    FROM contributors c
                    LEFT JOIN contributor_metrics m
                        ON m.contributor_key = c.contributor_key AND lower(m.repository) = ?
                    ORDER BY COALESCE(m.merged_prs, 0) DESC, c.confidence DESC, c.last_seen DESC
                    LIMIT ?
                    """,
                    (repo_key, bounded),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM contributors
                    ORDER BY confidence DESC, last_seen DESC
                    LIMIT ?
                    """,
                    (bounded,),
                ).fetchall()
        out: list[dict] = []
        for row in rows:
            item = self._decode_contributor(row)
            if repo_key:
                if row["m_repository"] is not None:
                    try:
                        roles = json.loads(row["m_earned_roles_json"] or "[]")
                    except ValueError:
                        roles = []
                    item["metrics"] = {
                        "repository": str(row["m_repository"]),
                        "merged_prs": int(row["m_merged_prs"] or 0),
                        "open_prs": int(row["m_open_prs"] or 0),
                        "closed_unmerged_prs": int(row["m_closed_unmerged_prs"] or 0),
                        "issues_opened": int(row["m_issues_opened"] or 0),
                        "reviews_comments": int(row["m_reviews_comments"] or 0),
                        "first_contribution_at": str(row["m_first_contribution_at"] or ""),
                        "last_contribution_at": str(row["m_last_contribution_at"] or ""),
                        "contributions_30d": int(row["m_contributions_30d"] or 0),
                        "contributions_90d": int(row["m_contributions_90d"] or 0),
                        "discord_messages_30d": int(row["m_discord_messages_30d"] or 0),
                        "discord_messages_90d": int(row["m_discord_messages_90d"] or 0),
                        "discord_active_days_30d": int(row["m_discord_active_days_30d"] or 0),
                        "discord_active_days_90d": int(row["m_discord_active_days_90d"] or 0),
                        "aria_reviewed_prs": int(row["m_aria_reviewed_prs"] or 0),
                        "coauthored_prs": int(row["m_coauthored_prs"] or 0),
                        "merge_rate": float(row["m_merge_rate"] or 0.0),
                        "earned_roles": [str(r) for r in roles if str(r).strip()] if isinstance(roles, list) else [],
                        "activity_tier": str(row["m_activity_tier"] or "new"),
                        "refreshed_at": str(row["m_refreshed_at"] or ""),
                    }
                else:
                    item["metrics"] = None
            out.append(item)
        return out

    def upsert_contributor_candidate(
        self,
        *,
        discord_user_id: str,
        github_login: str,
        score: float,
        status: str = "pending",
        github_id: int | None = None,
        evidence: list[dict] | tuple[dict, ...] = (),
        discord_username: str = "",
        discord_display_name: str = "",
        discord_left_server: bool | None = None,
        updated_at: str = "",
    ) -> bool:
        uid = str(discord_user_id or "").strip()
        login = (github_login or "").strip()
        if not is_discord_id(uid) or not login or not _LOGIN.fullmatch(login):
            return False
        clamped_score = max(0.0, min(1.0, float(score)))
        if clamped_score <= 0.0:
            return False
        st = (status or "pending").strip().lower()
        if st not in {"pending", "accepted", "rejected", "superseded"}:
            st = "pending"
        gh_id = github_id if isinstance(github_id, int) and not isinstance(github_id, bool) and github_id > 0 else None
        ts = (updated_at or "").strip() or iso(datetime.now(UTC))
        ev_list = self._filter_evidence_rows(evidence)
        if self._positive_evidence_weight(ev_list) <= 0.0:
            return False
        left_param = int(bool(discord_left_server)) if discord_left_server is not None else None
        with self._lock:
            if uid in self._non_user_snowflake_ids_locked():
                return False
            self._conn.execute(
                """
                INSERT INTO contributor_candidates (
                    discord_user_id, github_login_lower, github_login, github_id,
                    score, status, evidence_json, discord_username, discord_display_name,
                    discord_left_server, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, 0), ?)
                ON CONFLICT(discord_user_id, github_login_lower) DO UPDATE SET
                    github_login = excluded.github_login,
                    github_id = COALESCE(excluded.github_id, contributor_candidates.github_id),
                    score = excluded.score,
                    status = CASE
                        WHEN contributor_candidates.status = 'rejected' AND excluded.status = 'pending'
                        THEN 'rejected'
                        ELSE excluded.status
                    END,
                    evidence_json = excluded.evidence_json,
                    discord_username = CASE WHEN excluded.discord_username != '' THEN excluded.discord_username ELSE contributor_candidates.discord_username END,
                    discord_display_name = CASE WHEN excluded.discord_display_name != '' THEN excluded.discord_display_name ELSE contributor_candidates.discord_display_name END,
                    discord_left_server = CASE WHEN ? IS NOT NULL THEN ? ELSE contributor_candidates.discord_left_server END,
                    updated_at = excluded.updated_at
                """,
                (
                    uid,
                    login.lower(),
                    login,
                    gh_id,
                    clamped_score,
                    st,
                    json.dumps(ev_list),
                    str(discord_username or "").strip()[:100],
                    str(discord_display_name or "").strip()[:100],
                    left_param,
                    ts,
                    left_param,
                    left_param,
                ),
            )
            self._conn.commit()
        return True

    def list_contributor_candidates(
        self,
        *,
        discord_user_id: str | None = None,
        status: str | None = None,
        max_score: float | None = None,
        limit: int = 200,
    ) -> list[dict]:
        bounded = max(1, min(int(limit), 1000))
        clauses: list[str] = []
        params: list[object] = []
        if discord_user_id is not None and str(discord_user_id).strip():
            clauses.append("discord_user_id = ?")
            params.append(str(discord_user_id).strip())
        if status is not None and str(status).strip():
            clauses.append("status = ?")
            params.append(str(status).strip().lower())
        if max_score is not None:
            clauses.append("score <= ?")
            params.append(float(max_score))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(bounded)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM contributor_candidates
                {where}
                ORDER BY score DESC, updated_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [self._decode_candidate(row) for row in rows]

    def upsert_contributor_metrics(
        self,
        contributor_key: str,
        repository: str,
        metrics: dict,
    ) -> dict:
        key = (contributor_key or "").strip()
        repo = (repository or "").strip().lower()
        if not key or not _REPO.fullmatch(repo):
            raise ValueError("Invalid contributor_key or repository")
        refreshed = str(metrics.get("refreshed_at") or "").strip() or iso(datetime.now(UTC))
        earned = metrics.get("earned_roles")
        earned_list = [str(r) for r in earned if str(r).strip()] if isinstance(earned, (list, tuple)) else []
        tier = str(metrics.get("activity_tier") or "new").strip().lower()
        if tier not in {"core", "active", "new", "dormant"}:
            tier = "new"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO contributor_metrics (
                    contributor_key, repository, merged_prs, open_prs, closed_unmerged_prs,
                    issues_opened, reviews_comments, first_contribution_at, last_contribution_at,
                    contributions_30d, contributions_90d, discord_messages_30d, discord_messages_90d,
                    discord_active_days_30d, discord_active_days_90d, aria_reviewed_prs,
                    coauthored_prs, merge_rate, earned_roles_json, activity_tier, refreshed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(contributor_key, repository) DO UPDATE SET
                    merged_prs = excluded.merged_prs,
                    open_prs = excluded.open_prs,
                    closed_unmerged_prs = excluded.closed_unmerged_prs,
                    issues_opened = excluded.issues_opened,
                    reviews_comments = excluded.reviews_comments,
                    first_contribution_at = excluded.first_contribution_at,
                    last_contribution_at = excluded.last_contribution_at,
                    contributions_30d = excluded.contributions_30d,
                    contributions_90d = excluded.contributions_90d,
                    discord_messages_30d = excluded.discord_messages_30d,
                    discord_messages_90d = excluded.discord_messages_90d,
                    discord_active_days_30d = excluded.discord_active_days_30d,
                    discord_active_days_90d = excluded.discord_active_days_90d,
                    aria_reviewed_prs = excluded.aria_reviewed_prs,
                    coauthored_prs = excluded.coauthored_prs,
                    merge_rate = excluded.merge_rate,
                    earned_roles_json = excluded.earned_roles_json,
                    activity_tier = excluded.activity_tier,
                    refreshed_at = excluded.refreshed_at
                """,
                (
                    key,
                    repo,
                    max(0, int(metrics.get("merged_prs") or 0)),
                    max(0, int(metrics.get("open_prs") or 0)),
                    max(0, int(metrics.get("closed_unmerged_prs") or 0)),
                    max(0, int(metrics.get("issues_opened") or 0)),
                    max(0, int(metrics.get("reviews_comments") or 0)),
                    str(metrics.get("first_contribution_at") or "").strip(),
                    str(metrics.get("last_contribution_at") or "").strip(),
                    max(0, int(metrics.get("contributions_30d") or 0)),
                    max(0, int(metrics.get("contributions_90d") or 0)),
                    max(0, int(metrics.get("discord_messages_30d") or 0)),
                    max(0, int(metrics.get("discord_messages_90d") or 0)),
                    max(0, int(metrics.get("discord_active_days_30d") or 0)),
                    max(0, int(metrics.get("discord_active_days_90d") or 0)),
                    max(0, int(metrics.get("aria_reviewed_prs") or 0)),
                    max(0, int(metrics.get("coauthored_prs") or 0)),
                    max(0.0, min(1.0, float(metrics.get("merge_rate") or 0.0))),
                    json.dumps(earned_list),
                    tier,
                    refreshed,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM contributor_metrics WHERE contributor_key = ? AND repository = ?",
                (key, repo),
            ).fetchone()
        return self._decode_contributor_metrics(row)

    def get_contributor_metrics(self, contributor_key: str, repository: str) -> dict | None:
        key = (contributor_key or "").strip()
        repo = (repository or "").strip().lower()
        if not key or not repo:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM contributor_metrics WHERE contributor_key = ? AND lower(repository) = ?",
                (key, repo),
            ).fetchone()
        return self._decode_contributor_metrics(row) if row else None

    def contributor_discord_activity_stats(
        self,
        discord_user_id: str,
        *,
        guild_id: str | None = None,
        start_day_30d: str,
        start_day_90d: str,
        end_day: str,
        member_hash: str = "",
    ) -> dict:
        """Compute 30d/90d Discord message counts and active days from daily logs + insights_active_members."""
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            return {
                "discord_messages_30d": 0,
                "discord_messages_90d": 0,
                "discord_active_days_30d": 0,
                "discord_active_days_90d": 0,
            }
        gid = str(guild_id or "").strip() if guild_id else ""
        with self._lock:
            if gid:
                daily_rows = self._conn.execute(
                    """
                    SELECT day, SUM(messages) AS msgs
                    FROM contributor_discord_daily
                    WHERE guild_id = ? AND discord_user_id = ? AND day >= ? AND day <= ?
                    GROUP BY day
                    """,
                    (gid, uid, start_day_90d, end_day),
                ).fetchall()
            else:
                daily_rows = self._conn.execute(
                    """
                    SELECT day, SUM(messages) AS msgs
                    FROM contributor_discord_daily
                    WHERE discord_user_id = ? AND day >= ? AND day <= ?
                    GROUP BY day
                    """,
                    (uid, start_day_90d, end_day),
                ).fetchall()

            insight_days: set[str] = set()
            if member_hash:
                if gid:
                    i_rows = self._conn.execute(
                        """
                        SELECT DISTINCT day FROM insights_active_members
                        WHERE guild_id = ? AND member_hash = ? AND day >= ? AND day <= ?
                        """,
                        (gid, member_hash, start_day_90d, end_day),
                    ).fetchall()
                else:
                    i_rows = self._conn.execute(
                        """
                        SELECT DISTINCT day FROM insights_active_members
                        WHERE member_hash = ? AND day >= ? AND day <= ?
                        """,
                        (member_hash, start_day_90d, end_day),
                    ).fetchall()
                insight_days = {str(r["day"]) for r in i_rows if r["day"]}

        msgs_30 = 0
        msgs_90 = 0
        days_30: set[str] = set()
        days_90: set[str] = set()
        daily_days: set[str] = set()
        for row in daily_rows:
            day = str(row["day"])
            count = int(row["msgs"] or 0)
            if count > 0:
                daily_days.add(day)
                msgs_90 += count
                days_90.add(day)
                if day >= start_day_30d:
                    msgs_30 += count
                    days_30.add(day)
        # insights_active_members records days when the user sent at least 1 Discord message;
        # count 1 message per uncovered active day so 30d/90d msg counts match active-day history.
        for day in insight_days:
            days_90.add(day)
            if day not in daily_days:
                msgs_90 += 1
            if day >= start_day_30d:
                days_30.add(day)
                if day not in daily_days:
                    msgs_30 += 1
        return {
            "discord_messages_30d": msgs_30,
            "discord_messages_90d": msgs_90,
            "discord_active_days_30d": len(days_30),
            "discord_active_days_90d": len(days_90),
        }

    def aria_reviewed_pr_count(
        self,
        repository: str,
        *,
        github_user_id: int | None = None,
        github_login: str | None = None,
        discord_user_id: str | None = None,
    ) -> int:
        """Count distinct PRs on ``repository`` that Aria pre-reviewed for this contributor."""
        repo_lower = (repository or "").strip().lower()
        if not repo_lower:
            return 0
        pr_nums: set[int] = set()
        with self._lock:
            if isinstance(github_user_id, int) and github_user_id > 0:
                for row in self._conn.execute(
                    """
                    SELECT DISTINCT rt.number
                    FROM review_threads rt
                    INNER JOIN merged_pull_requests mpr
                        ON lower(mpr.repository) = lower(rt.repository) AND mpr.number = rt.number
                    WHERE lower(rt.repository) = ? AND mpr.github_user_id = ?
                    """,
                    (repo_lower, github_user_id),
                ).fetchall():
                    pr_nums.add(int(row["number"]))
            if github_login and github_login.strip():
                for row in self._conn.execute(
                    """
                    SELECT DISTINCT rt.number
                    FROM review_threads rt
                    INNER JOIN merged_pull_requests mpr
                        ON lower(mpr.repository) = lower(rt.repository) AND mpr.number = rt.number
                    WHERE lower(rt.repository) = ? AND lower(mpr.github_login) = ?
                    """,
                    (repo_lower, github_login.strip().lower()),
                ).fetchall():
                    pr_nums.add(int(row["number"]))
            if discord_user_id and is_discord_id(str(discord_user_id)):
                for row in self._conn.execute(
                    """
                    SELECT DISTINCT rt.number
                    FROM review_threads rt
                    INNER JOIN pr_link_posters plp
                        ON lower(plp.repo) = lower(rt.repository) AND plp.pr_number = rt.number
                    WHERE lower(rt.repository) = ? AND plp.discord_id = ?
                    """,
                    (repo_lower, str(discord_user_id)),
                ).fetchall():
                    pr_nums.add(int(row["number"]))
        return len(pr_nums)

    def coauthored_pr_count(
        self,
        repository: str,
        *,
        github_user_id: int | None = None,
        github_login: str | None = None,
    ) -> int:
        repo_lower = (repository or "").strip().lower()
        if not repo_lower:
            return 0
        with self._lock:
            if github_login and github_login.strip():
                row = self._conn.execute(
                    """
                    SELECT COUNT(DISTINCT number) AS c
                    FROM pull_request_coauthors
                    WHERE lower(repository) = ? AND github_login_lower = ?
                    """,
                    (repo_lower, github_login.strip().lower()),
                ).fetchone()
                return int(row["c"] or 0) if row else 0
            if isinstance(github_user_id, int) and github_user_id > 0:
                row = self._conn.execute(
                    """
                    SELECT COUNT(DISTINCT number) AS c
                    FROM pull_request_coauthors
                    WHERE lower(repository) = ? AND github_user_id = ?
                    """,
                    (repo_lower, github_user_id),
                ).fetchone()
                return int(row["c"] or 0) if row else 0
        return 0

    def earned_roles_for_contributor(
        self,
        repository: str,
        *,
        discord_user_id: str | None = None,
        github_login: str | None = None,
    ) -> list[str]:
        roles: list[str] = []
        with self._lock:
            if discord_user_id and is_discord_id(str(discord_user_id)):
                for row in self._conn.execute(
                    "SELECT role_key FROM role_grants WHERE discord_id = ? ORDER BY granted_at",
                    (str(discord_user_id),),
                ).fetchall():
                    rk = str(row["role_key"] or "").strip()
                    if rk and rk not in roles:
                        roles.append(rk)
            if github_login and github_login.strip():
                row = self._conn.execute(
                    """
                    SELECT roles_json FROM contributor_role_snapshots
                    WHERE lower(repository) = ? AND github_login_lower = ?
                    """,
                    ((repository or "").strip().lower(), github_login.strip().lower()),
                ).fetchone()
                if row and row["roles_json"]:
                    try:
                        snap_roles = json.loads(row["roles_json"])
                        if isinstance(snap_roles, list):
                            for r in snap_roles:
                                rk = str(r or "").strip()
                                if rk and rk not in roles:
                                    roles.append(rk)
                    except ValueError:
                        pass
        return roles

    def list_earned_roles_maps(
        self,
        repository: str,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Return ``(role_grants_by_discord, role_snapshots_by_login)`` for ``repository``."""
        repo = (repository or "").strip().lower()
        role_grants_by_discord: dict[str, list[str]] = {}
        role_snapshots_by_login: dict[str, list[str]] = {}
        with self._lock:
            for row in self._conn.execute(
                "SELECT discord_id, role_key FROM role_grants ORDER BY granted_at"
            ).fetchall():
                did = str(row["discord_id"] or "").strip()
                rk = str(row["role_key"] or "").strip()
                if did and rk:
                    bucket = role_grants_by_discord.setdefault(did, [])
                    if rk not in bucket:
                        bucket.append(rk)
            if repo:
                for row in self._conn.execute(
                    """
                    SELECT github_login_lower, roles_json
                    FROM contributor_role_snapshots
                    WHERE lower(repository) = ?
                    """,
                    (repo,),
                ).fetchall():
                    login_low = str(row["github_login_lower"] or "").strip().lower()
                    if not login_low:
                        continue
                    try:
                        parsed = json.loads(row["roles_json"] or "[]")
                    except ValueError:
                        parsed = []
                    if isinstance(parsed, list):
                        role_snapshots_by_login[login_low] = [
                            str(item).strip() for item in parsed if str(item or "").strip()
                        ]
        return role_grants_by_discord, role_snapshots_by_login

    def get_github_entity_cache(self, cache_key: str) -> tuple[object, str] | None:
        key = (cache_key or "").strip()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, fetched_at FROM github_entity_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["payload_json"])
        except ValueError:
            return None
        return payload, str(row["fetched_at"] or "")

    def save_github_entity_cache(self, cache_key: str, payload: object, fetched_at: str) -> None:
        key = (cache_key or "").strip()
        if not key:
            return
        ts = (fetched_at or "").strip() or iso(datetime.now(UTC))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO github_entity_cache (cache_key, payload_json, fetched_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at
                """,
                (key, json.dumps(payload), ts),
            )
            self._conn.commit()

    def upsert_contributor_pr(
        self,
        *,
        repository: str,
        pr_number: int,
        contributor_key: str,
        role: str = "author",
        title: str = "",
        state: str = "open",
        created_at: str = "",
        merged_at: str = "",
        url: str = "",
    ) -> None:
        """Record an authored or co-authored PR for a contributor."""
        repo = (repository or "").strip().lower()
        key = (contributor_key or "").strip()
        if not _REPO.fullmatch(repo) or not key or isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
            raise ValueError("Invalid contributor_prs key")
        role_clean = (role or "author").strip().lower()
        if role_clean not in {"author", "coauthor"}:
            raise ValueError("role must be author or coauthor")
        state_clean = (state or "open").strip().lower()
        if state_clean not in {"merged", "open", "closed"}:
            state_clean = "merged" if merged_at else "open"
        if merged_at:
            state_clean = "merged"
        pr_url = (url or "").strip() or f"https://github.com/{repository.strip()}/pull/{pr_number}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO contributor_prs (
                    repository, pr_number, contributor_key, role, title, state, created_at, merged_at, url
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository, pr_number, contributor_key, role) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE contributor_prs.title END,
                    state = CASE WHEN contributor_prs.state = 'merged' THEN 'merged' ELSE excluded.state END,
                    created_at = CASE WHEN excluded.created_at != '' AND (contributor_prs.created_at = '' OR excluded.created_at < contributor_prs.created_at) THEN excluded.created_at ELSE contributor_prs.created_at END,
                    merged_at = CASE WHEN excluded.merged_at != '' THEN excluded.merged_at ELSE contributor_prs.merged_at END,
                    url = CASE WHEN excluded.url != '' THEN excluded.url ELSE contributor_prs.url END
                """,
                (
                    repo,
                    pr_number,
                    key,
                    role_clean,
                    str(title or "").strip()[:300],
                    state_clean,
                    str(created_at or "").strip(),
                    str(merged_at or "").strip(),
                    pr_url[:400],
                ),
            )
            self._conn.commit()

    def list_contributor_prs(
        self,
        repository: str,
        contributor_key: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """Return ``(prs_page, total_count)`` newest-first for a contributor in ``repository``."""
        repo = (repository or "").strip().lower()
        key = (contributor_key or "").strip()
        if not repo or not key:
            return [], 0
        bounded = max(1, min(int(limit), 100))
        off = max(0, int(offset))
        with self._lock:
            total_row = self._conn.execute(
                "SELECT COUNT(*) FROM contributor_prs WHERE lower(repository) = ? AND contributor_key = ?",
                (repo, key),
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
            rows = self._conn.execute(
                """
                SELECT repository, pr_number, contributor_key, role, title, state, created_at, merged_at, url
                FROM contributor_prs
                WHERE lower(repository) = ? AND contributor_key = ?
                ORDER BY
                    CASE WHEN merged_at != '' THEN merged_at ELSE created_at END DESC,
                    pr_number DESC,
                    CASE WHEN role = 'author' THEN 0 ELSE 1 END ASC
                LIMIT ? OFFSET ?
                """,
                (repo, key, bounded, off),
            ).fetchall()
        items = [
            {
                "repository": str(r["repository"]),
                "pr_number": int(r["pr_number"]),
                "contributor_key": str(r["contributor_key"]),
                "role": str(r["role"] or "author"),
                "title": str(r["title"] or ""),
                "state": str(r["state"] or "open"),
                "created_at": str(r["created_at"] or ""),
                "merged_at": str(r["merged_at"] or ""),
                "url": str(r["url"] or ""),
            }
            for r in rows
        ]
        return items, total

    def get_contributor_pr_author(self, repository: str, pr_number: int) -> dict | None:
        """Look up the recorded PR author from ``contributor_prs`` joined with ``contributors``."""
        repo = (repository or "").strip().lower()
        if not repo or isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT c.contributor_key, c.github_login, c.github_id, c.is_maintainer_or_staff
                FROM contributor_prs cp
                INNER JOIN contributors c ON c.contributor_key = cp.contributor_key
                WHERE lower(cp.repository) = ? AND cp.pr_number = ? AND cp.role = 'author'
                  AND c.github_login IS NOT NULL AND c.github_login != ''
                LIMIT 1
                """,
                (repo, pr_number),
            ).fetchone()
        if row is None:
            return None
        raw_id = row["github_id"]
        gh_id = int(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0 else None
        return {
            "contributor_key": str(row["contributor_key"]),
            "github_login": str(row["github_login"]),
            "github_id": gh_id,
            "is_maintainer_or_staff": bool(row["is_maintainer_or_staff"] or 0),
        }

    def contributor_pr_count_for_login(
        self,
        github_login: str,
        repository: str | None = None,
        *,
        github_id: int | None = None,
    ) -> int:
        """Return distinct PR count in ``contributor_prs`` for a GitHub login/id."""
        with self._lock:
            return self._contributor_pr_count_locked(
                github_login,
                repository,
                github_id=github_id,
            )

    def contributor_pr_metrics(
        self,
        repository: str,
        contributor_key: str,
        *,
        now: datetime | None = None,
    ) -> dict:
        """Compute PR counts and 30d/90d activity directly from ``contributor_prs``."""
        repo = (repository or "").strip().lower()
        key = (contributor_key or "").strip()
        if not repo or not key:
            return {
                "merged_prs": 0,
                "open_prs": 0,
                "closed_unmerged_prs": 0,
                "coauthored_prs": 0,
                "contributions_30d": 0,
                "contributions_90d": 0,
                "first_contribution_at": "",
                "last_contribution_at": "",
            }
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        else:
            moment = moment.astimezone(UTC)
        cutoff_30 = moment - timedelta(days=30)
        cutoff_90 = moment - timedelta(days=90)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT pr_number, role, state, created_at, merged_at
                FROM contributor_prs
                WHERE lower(repository) = ? AND contributor_key = ?
                """,
                (repo, key),
            ).fetchall()
        merged_nums: set[int] = set()
        open_nums: set[int] = set()
        closed_nums: set[int] = set()
        coauthor_nums: set[int] = set()
        contrib_30_nums: set[int] = set()
        contrib_90_nums: set[int] = set()
        timestamps: list[str] = []
        for r in rows:
            num = int(r["pr_number"])
            role = str(r["role"] or "author")
            state = str(r["state"] or "open").lower()
            merged_at = str(r["merged_at"] or "").strip()
            created_at = str(r["created_at"] or "").strip()
            if role == "coauthor" and (state == "merged" or merged_at):
                coauthor_nums.add(num)
            if state == "merged" or merged_at:
                merged_nums.add(num)
            elif state == "open":
                open_nums.add(num)
            else:
                closed_nums.add(num)
            eff_ts = merged_at or created_at
            if eff_ts:
                timestamps.append(eff_ts)
                try:
                    dt = parse_time(eff_ts)
                    if dt >= cutoff_90:
                        contrib_90_nums.add(num)
                        if dt >= cutoff_30:
                            contrib_30_nums.add(num)
                except Exception:
                    pass
        open_nums -= merged_nums
        closed_nums -= merged_nums
        closed_nums -= open_nums
        return {
            "merged_prs": len(merged_nums),
            "open_prs": len(open_nums),
            "closed_unmerged_prs": len(closed_nums),
            "coauthored_prs": len(coauthor_nums),
            "contributions_30d": len(contrib_30_nums),
            "contributions_90d": len(contrib_90_nums),
            "first_contribution_at": min(timestamps) if timestamps else "",
            "last_contribution_at": max(timestamps) if timestamps else "",
        }

    def list_monthly_merged_pr_records(
        self,
        repository: str,
        *,
        month_start: datetime,
        month_end: datetime,
    ) -> dict:
        """Read-only snapshot of merged PR rows (including co-authors) in ``[month_start, month_end)`` UTC."""
        repo = (repository or "").strip().lower()
        if not repo:
            return {
                "contributor_pr_rows": [],
                "legacy_pull_rows": [],
                "legacy_coauthor_rows": [],
                "contributors_by_key": {},
                "contributors_by_login": {},
                "contributors_by_gh_id": {},
                "metrics_by_key": {},
                "github_names_by_login": {},
                "role_grants_by_discord": {},
                "role_snapshots_by_login": {},
            }

        def _in_window(ts: object) -> bool:
            raw = str(ts or "").strip()
            if not raw:
                return False
            try:
                dt = parse_time(raw)
            except Exception:
                return False
            return month_start <= dt < month_end

        with self._lock:
            cp_raw = self._conn.execute(
                """
                SELECT pr_number, contributor_key, role, merged_at
                FROM contributor_prs
                WHERE lower(repository) = ? AND merged_at != ''
                """,
                (repo,),
            ).fetchall()
            legacy_pulls_raw = self._conn.execute(
                """
                SELECT number, github_user_id, github_login, merged_at, is_coauthor
                FROM merged_pull_requests
                WHERE lower(repository) = ? AND merged_at != ''
                """,
                (repo,),
            ).fetchall()
            legacy_coauthors_raw = self._conn.execute(
                """
                SELECT number, github_user_id, github_login, merged_at
                FROM pull_request_coauthors
                WHERE lower(repository) = ? AND merged_at != ''
                """,
                (repo,),
            ).fetchall()

            cp_rows = [
                {
                    "pr_number": int(r["pr_number"]),
                    "contributor_key": str(r["contributor_key"] or "").strip(),
                    "role": "coauthor" if str(r["role"] or "").lower() == "coauthor" else "author",
                    "merged_at": str(r["merged_at"] or "").strip(),
                }
                for r in cp_raw
                if _in_window(r["merged_at"])
            ]
            legacy_pull_rows = [
                {
                    "pr_number": int(r["number"]),
                    "github_user_id": int(r["github_user_id"] or 0),
                    "github_login": str(r["github_login"] or "").strip(),
                    "role": "coauthor" if int(r["is_coauthor"] or 0) else "author",
                    "merged_at": str(r["merged_at"] or "").strip(),
                }
                for r in legacy_pulls_raw
                if _in_window(r["merged_at"])
            ]
            legacy_coauthor_rows = [
                {
                    "pr_number": int(r["number"]),
                    "github_user_id": int(r["github_user_id"] or 0),
                    "github_login": str(r["github_login"] or "").strip(),
                    "role": "coauthor",
                    "merged_at": str(r["merged_at"] or "").strip(),
                }
                for r in legacy_coauthors_raw
                if _in_window(r["merged_at"])
            ]

            contributors_by_key: dict[str, dict] = {}
            contributors_by_login: dict[str, dict] = {}
            contributors_by_gh_id: dict[int, dict] = {}
            for row in self._conn.execute("SELECT * FROM contributors").fetchall():
                decoded = self._decode_contributor(row)
                ckey = decoded["contributor_key"]
                contributors_by_key[ckey] = decoded
                gh_login = (decoded.get("github_login") or "").strip().lower()
                if gh_login:
                    contributors_by_login[gh_login] = decoded
                gh_id = decoded.get("github_id")
                if isinstance(gh_id, int) and gh_id > 0:
                    contributors_by_gh_id[gh_id] = decoded

            metrics_by_key: dict[str, dict] = {}
            for row in self._conn.execute(
                "SELECT * FROM contributor_metrics WHERE lower(repository) = ?",
                (repo,),
            ).fetchall():
                decoded_m = self._decode_contributor_metrics(row)
                metrics_by_key[decoded_m["contributor_key"]] = decoded_m

            github_names_by_login: dict[str, dict[str, str]] = {}
            for row in self._conn.execute(
                "SELECT github_login, name, commit_name FROM github_users_cache"
            ).fetchall():
                login_low = str(row["github_login"] or "").strip().lower()
                if login_low:
                    github_names_by_login[login_low] = {
                        "name": str(row["name"] or "").strip(),
                        "commit_name": str(row["commit_name"] or "").strip(),
                    }

            role_grants_by_discord: dict[str, list[str]] = {}
            for row in self._conn.execute(
                "SELECT discord_id, role_key FROM role_grants ORDER BY granted_at"
            ).fetchall():
                did = str(row["discord_id"] or "").strip()
                rk = str(row["role_key"] or "").strip()
                if did and rk:
                    role_grants_by_discord.setdefault(did, [])
                    if rk not in role_grants_by_discord[did]:
                        role_grants_by_discord[did].append(rk)

            role_snapshots_by_login: dict[str, list[str]] = {}
            for row in self._conn.execute(
                "SELECT github_login_lower, roles_json FROM contributor_role_snapshots WHERE lower(repository) = ?",
                (repo,),
            ).fetchall():
                login_low = str(row["github_login_lower"] or "").strip().lower()
                if not login_low:
                    continue
                try:
                    parsed = json.loads(row["roles_json"] or "[]")
                except ValueError:
                    parsed = []
                if isinstance(parsed, list):
                    role_snapshots_by_login[login_low] = [
                        str(item).strip() for item in parsed if str(item or "").strip()
                    ]

        return {
            "contributor_pr_rows": cp_rows,
            "legacy_pull_rows": legacy_pull_rows,
            "legacy_coauthor_rows": legacy_coauthor_rows,
            "contributors_by_key": contributors_by_key,
            "contributors_by_login": contributors_by_login,
            "contributors_by_gh_id": contributors_by_gh_id,
            "metrics_by_key": metrics_by_key,
            "github_names_by_login": github_names_by_login,
            "role_grants_by_discord": role_grants_by_discord,
            "role_snapshots_by_login": role_snapshots_by_login,
        }

    def upsert_contributor_github_event(
        self,
        *,
        repository: str,
        event_type: str,
        item_key: str,
        contributor_key: str,
        created_at: str = "",
    ) -> None:
        """Record an idempotent GitHub issue, PR review, or PR comment event for metrics."""
        repo = (repository or "").strip().lower()
        etype = (event_type or "").strip().lower()
        ikey = str(item_key or "").strip()
        ckey = (contributor_key or "").strip()
        if not _REPO.fullmatch(repo) or etype not in {"issue", "pr_review", "pr_comment"} or not ikey or not ckey:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO contributor_github_events (repository, event_type, item_key, contributor_key, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repository, event_type, item_key, contributor_key) DO UPDATE SET
                    created_at = CASE WHEN excluded.created_at != '' AND contributor_github_events.created_at = '' THEN excluded.created_at ELSE contributor_github_events.created_at END
                """,
                (repo, etype, ikey[:120], ckey, str(created_at or "").strip()),
            )
            self._conn.commit()

    def contributor_github_event_stats(
        self,
        repository: str,
        contributor_key: str,
        *,
        now: datetime | None = None,
    ) -> dict:
        """Aggregate issues_opened, reviews_comments, and 30d/90d event counts."""
        repo = (repository or "").strip().lower()
        key = (contributor_key or "").strip()
        if not repo or not key:
            return {
                "issues_opened": 0,
                "reviews_comments": 0,
                "events_30d": 0,
                "events_90d": 0,
                "first_event_at": "",
                "last_event_at": "",
            }
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        else:
            moment = moment.astimezone(UTC)
        cutoff_30 = moment - timedelta(days=30)
        cutoff_90 = moment - timedelta(days=90)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_type, created_at
                FROM contributor_github_events
                WHERE lower(repository) = ? AND contributor_key = ?
                """,
                (repo, key),
            ).fetchall()
        issues = 0
        reviews = 0
        ev_30 = 0
        ev_90 = 0
        timestamps: list[str] = []
        for r in rows:
            etype = str(r["event_type"] or "")
            if etype == "issue":
                issues += 1
            elif etype in {"pr_review", "pr_comment"}:
                reviews += 1
            ts = str(r["created_at"] or "").strip()
            if ts:
                timestamps.append(ts)
                try:
                    dt = parse_time(ts)
                    if dt >= cutoff_90:
                        ev_90 += 1
                        if dt >= cutoff_30:
                            ev_30 += 1
                except Exception:
                    pass
        return {
            "issues_opened": issues,
            "reviews_comments": reviews,
            "events_30d": ev_30,
            "events_90d": ev_90,
            "first_event_at": min(timestamps) if timestamps else "",
            "last_event_at": max(timestamps) if timestamps else "",
        }

    def get_crawl_state(self, crawl_key: str) -> dict | None:
        key = (crawl_key or "").strip()
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM crawl_state WHERE crawl_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "crawl_key": str(row["crawl_key"]),
            "repository": str(row["repository"]),
            "phase": str(row["phase"] or "idle"),
            "cursor": str(row["cursor"] or ""),
            "status": str(row["status"] or "pending"),
            "items_processed": int(row["items_processed"] or 0),
            "last_synced_at": str(row["last_synced_at"] or ""),
            "last_error": str(row["last_error"] or ""),
            "updated_at": str(row["updated_at"] or ""),
        }

    def save_crawl_state(
        self,
        crawl_key: str,
        repository: str,
        *,
        phase: str = "idle",
        cursor: str = "",
        status: str = "in_progress",
        items_processed: int = 0,
        last_synced_at: str = "",
        last_error: str = "",
        updated_at: str = "",
    ) -> dict:
        key = (crawl_key or "").strip()
        repo = (repository or "").strip().lower()
        if not key or not _REPO.fullmatch(repo):
            raise ValueError("Invalid crawl_state key or repository")
        now_ts = (updated_at or "").strip() or iso(datetime.now(UTC))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO crawl_state (
                    crawl_key, repository, phase, cursor, status,
                    items_processed, last_synced_at, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(crawl_key) DO UPDATE SET
                    repository = excluded.repository,
                    phase = excluded.phase,
                    cursor = excluded.cursor,
                    status = excluded.status,
                    items_processed = excluded.items_processed,
                    last_synced_at = CASE WHEN excluded.last_synced_at != '' THEN excluded.last_synced_at ELSE crawl_state.last_synced_at END,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (
                    key,
                    repo,
                    str(phase or "idle")[:60],
                    str(cursor or ""),
                    str(status or "in_progress")[:40],
                    max(0, int(items_processed)),
                    str(last_synced_at or "").strip(),
                    str(last_error or "").strip()[:500],
                    now_ts,
                ),
            )
            self._conn.commit()
        return self.get_crawl_state(key) or {}

    @staticmethod
    def _clean_verified_field(raw: object, *, limit: int = 120) -> str:
        text = "".join(ch for ch in str(raw or "") if ord(ch) >= 32).strip()
        return text[:limit]

    @staticmethod
    def _normalize_verified_email(raw: object) -> str:
        email = "".join(ch for ch in str(raw or "") if ord(ch) >= 32).strip()
        if not email or len(email) > 320 or any(ch.isspace() for ch in email):
            raise ValueError("Invalid verified member email")
        local, sep, domain = email.partition("@")
        if not sep or not local or not domain or "." not in domain:
            raise ValueError("Invalid verified member email")
        return email

    @staticmethod
    def _verified_member_row(row: sqlite3.Row) -> dict:
        keys = row.keys()
        github_login = str(row["github_login"] or "") if "github_login" in keys else ""
        return {
            "discord_user_id": str(row["discord_user_id"]),
            "discord_username": str(row["discord_username"] or ""),
            "discord_global_name": str(row["discord_global_name"] or ""),
            "email": str(row["email"] or ""),
            "email_verified": bool(row["email_verified"]),
            "guild_id": str(row["guild_id"] or ""),
            "role_assigned_at": row["role_assigned_at"] or None,
            "verified_at": str(row["verified_at"] or ""),
            "updated_at": str(row["updated_at"] or ""),
            "github_login": github_login,
        }

    _VERIFIED_MEMBER_SELECT = """
        SELECT
            vm.discord_user_id,
            vm.discord_username,
            vm.discord_global_name,
            vm.email,
            vm.email_verified,
            vm.guild_id,
            vm.role_assigned_at,
            vm.verified_at,
            vm.updated_at,
            COALESCE(
                NULLIF(gl.github_login, ''),
                NULLIF(c.github_login, ''),
                (
                    SELECT gdm.github_login
                    FROM github_discord_matches gdm
                    WHERE gdm.discord_id = vm.discord_user_id
                    ORDER BY gdm.confidence DESC, gdm.matched_at DESC
                    LIMIT 1
                ),
                ''
            ) AS github_login
        FROM verified_members vm
        LEFT JOIN github_links gl ON gl.discord_id = vm.discord_user_id
        LEFT JOIN contributors c ON c.discord_user_id = vm.discord_user_id
    """

    def upsert_verified_member(
        self,
        discord_user_id: str,
        *,
        discord_username: str = "",
        discord_global_name: str = "",
        email: str,
        email_verified: bool = False,
        guild_id: str = "",
        role_assigned_at: str | None = None,
        verified_at: str | None = None,
        updated_at: str | None = None,
        session_id: str | None = None,
    ) -> dict:
        """Upsert a Discord OAuth verified member record (never stores OAuth tokens)."""
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            raise ValueError("Invalid Discord user ID")
        clean_email = self._normalize_verified_email(email)
        clean_guild = str(guild_id or "").strip()
        if clean_guild and not is_discord_id(clean_guild):
            raise ValueError("Invalid Discord guild ID")
        clean_username = self._clean_verified_field(discord_username, limit=120)
        clean_global_name = self._clean_verified_field(discord_global_name, limit=120)
        clean_sid = _sanitize_verification_session_id(session_id)
        now_ts = iso(datetime.now(UTC))
        v_at = self._clean_verified_field(verified_at, limit=64) or now_ts
        u_at = self._clean_verified_field(updated_at, limit=64) or now_ts
        r_at = self._clean_verified_field(role_assigned_at, limit=64) if role_assigned_at else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO verified_members (
                    discord_user_id,
                    discord_username,
                    discord_global_name,
                    email,
                    email_verified,
                    guild_id,
                    role_assigned_at,
                    verified_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(discord_user_id) DO UPDATE SET
                    discord_username = excluded.discord_username,
                    discord_global_name = excluded.discord_global_name,
                    email = excluded.email,
                    email_verified = excluded.email_verified,
                    guild_id = CASE WHEN excluded.guild_id != '' THEN excluded.guild_id ELSE verified_members.guild_id END,
                    role_assigned_at = COALESCE(excluded.role_assigned_at, verified_members.role_assigned_at),
                    verified_at = COALESCE(NULLIF(verified_members.verified_at, ''), excluded.verified_at),
                    updated_at = excluded.updated_at
                """,
                (
                    uid,
                    clean_username,
                    clean_global_name,
                    clean_email,
                    1 if email_verified else 0,
                    clean_guild,
                    r_at,
                    v_at,
                    u_at,
                ),
            )
            self._conn.execute(
                """
                UPDATE verification_join_state
                SET
                    verified_at = COALESCE(NULLIF(verified_at, ''), ?),
                    status = 'verified',
                    left_unverified_at = NULL,
                    updated_at = ?
                WHERE discord_user_id = ? AND (? = '' OR guild_id = ?)
                """,
                (v_at, u_at, uid, clean_guild, clean_guild),
            )
            if clean_sid:
                self._conn.execute(
                    """
                    UPDATE verification_funnel_events
                    SET discord_user_id = ?
                    WHERE session_id = ?
                      AND discord_user_id = ''
                      AND (? = '' OR guild_id = '')
                    """,
                    (uid, clean_sid, clean_guild),
                )
                if clean_guild:
                    self._conn.execute(
                        """
                        UPDATE verification_funnel_events
                        SET discord_user_id = ?
                        WHERE session_id = ?
                          AND discord_user_id = ''
                          AND guild_id = ?
                        """,
                        (uid, clean_sid, clean_guild),
                    )
            self._conn.commit()
        return self.get_verified_member(uid) or {}

    def mark_verified_member_role_assigned(
        self,
        discord_user_id: str,
        role_assigned_at: str | None = None,
    ) -> dict | None:
        """Record when the Verified Discord role was assigned for a verified member."""
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            raise ValueError("Invalid Discord user ID")
        ts = self._clean_verified_field(role_assigned_at, limit=64) or iso(datetime.now(UTC))
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE verified_members
                SET role_assigned_at = ?, updated_at = ?
                WHERE discord_user_id = ?
                """,
                (ts, ts, uid),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_verified_member(uid)

    def get_verified_member(self, discord_user_id: str) -> dict | None:
        """Fetch one verified member by Discord user ID with any linked GitHub login."""
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(uid):
            return None
        with self._lock:
            row = self._conn.execute(
                f"{self._VERIFIED_MEMBER_SELECT} WHERE vm.discord_user_id = ?",
                (uid,),
            ).fetchone()
        return None if row is None else self._verified_member_row(row)

    @staticmethod
    def _verified_search_clause(query: str) -> tuple[str, tuple[object, ...]]:
        q = (query or "").strip()
        if not q:
            return "", ()
        escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        clause = """
            WHERE (
                lower(base.discord_user_id) LIKE lower(?) ESCAPE '\\'
                OR lower(base.discord_username) LIKE lower(?) ESCAPE '\\'
                OR lower(base.discord_global_name) LIKE lower(?) ESCAPE '\\'
                OR lower(base.email) LIKE lower(?) ESCAPE '\\'
                OR lower(base.github_login) LIKE lower(?) ESCAPE '\\'
            )
        """
        return clause, (like, like, like, like, like)

    def list_verified_members(
        self,
        *,
        query: str = "",
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict]:
        """List verified members joined with linked GitHub logins, newest first."""
        bounded_limit = max(1, min(int(limit), 10000))
        bounded_offset = max(0, int(offset))
        where_clause, params = self._verified_search_clause(query)
        sql = f"""
            SELECT * FROM ({self._VERIFIED_MEMBER_SELECT}) AS base
            {where_clause}
            ORDER BY base.verified_at DESC, base.discord_user_id ASC
            LIMIT ? OFFSET ?
        """
        with self._lock:
            rows = self._conn.execute(sql, (*params, bounded_limit, bounded_offset)).fetchall()
        return [self._verified_member_row(row) for row in rows]

    def count_verified_members(self, *, query: str = "") -> int:
        """Count verified members, optionally filtered by search query."""
        where_clause, params = self._verified_search_clause(query)
        if not where_clause:
            with self._lock:
                row = self._conn.execute("SELECT COUNT(*) FROM verified_members").fetchone()
            return int(row[0]) if row else 0
        sql = f"SELECT COUNT(*) FROM ({self._VERIFIED_MEMBER_SELECT}) AS base {where_clause}"
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return int(row[0]) if row else 0

    def verified_members_summary(self) -> dict[str, int]:
        """Aggregate counts across all verified members."""
        sql = f"""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN base.email_verified != 0 THEN 1 ELSE 0 END), 0) AS email_verified,
                COALESCE(SUM(CASE WHEN base.role_assigned_at IS NOT NULL AND base.role_assigned_at != '' THEN 1 ELSE 0 END), 0) AS role_assigned,
                COALESCE(SUM(CASE WHEN base.github_login != '' THEN 1 ELSE 0 END), 0) AS github_linked
            FROM ({self._VERIFIED_MEMBER_SELECT}) AS base
        """
        with self._lock:
            row = self._conn.execute(sql).fetchone()
        if row is None:
            return {"total": 0, "email_verified": 0, "role_assigned": 0, "github_linked": 0}
        return {
            "total": int(row["total"] or 0),
            "email_verified": int(row["email_verified"] or 0),
            "role_assigned": int(row["role_assigned"] or 0),
            "github_linked": int(row["github_linked"] or 0),
        }

    @staticmethod
    def _normalize_funnel_ts(raw: str | datetime | None) -> str:
        if raw is None:
            return iso(datetime.now(UTC))
        if isinstance(raw, datetime):
            moment = raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
            return iso(moment)
        text = str(raw).strip()
        if not text:
            return iso(datetime.now(UTC))
        return iso(parse_time(text))

    def record_verification_member_join(
        self,
        guild_id: str,
        discord_user_id: str,
        *,
        unverified_assigned: bool = False,
        already_verified: bool = False,
        joined_at: str | datetime | None = None,
    ) -> dict[str, object]:
        """Record a non-bot member join for verification funnel tracking.

        Handles rejoins cleanly:
        - Skips members already holding Verified or already in verified_members.
        - Deduplicates rapid duplicate gateway join events within 60s while unverified.
        - Resets status back to ``unverified`` on rejoin after leaving before verifying.
        """
        gid = str(guild_id or "").strip()
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(gid) or not is_discord_id(uid):
            raise ValueError("Invalid Discord guild or user ID")
        ts = self._normalize_funnel_ts(joined_at)
        assigned_int = 1 if unverified_assigned else 0
        with self._lock:
            if already_verified:
                return {"recorded": False, "reason": "already_verified"}
            verified_row = self._conn.execute(
                "SELECT verified_at FROM verified_members WHERE discord_user_id = ?",
                (uid,),
            ).fetchone()
            if verified_row is not None and str(verified_row["verified_at"] or "").strip():
                existing_verified_at = str(verified_row["verified_at"]).strip()
                self._conn.execute(
                    """
                    UPDATE verification_join_state
                    SET status = 'verified',
                        verified_at = COALESCE(NULLIF(verified_at, ''), ?),
                        left_unverified_at = NULL,
                        updated_at = ?
                    WHERE guild_id = ? AND discord_user_id = ?
                    """,
                    (existing_verified_at, ts, gid, uid),
                )
                self._conn.commit()
                return {"recorded": False, "reason": "already_verified"}

            existing = self._conn.execute(
                """
                SELECT first_joined_at, last_joined_at, join_count, unverified_assigned, status
                FROM verification_join_state
                WHERE guild_id = ? AND discord_user_id = ?
                """,
                (gid, uid),
            ).fetchone()
            if existing is not None and str(existing["status"]) == "unverified":
                try:
                    prev_dt = parse_time(str(existing["last_joined_at"]))
                    curr_dt = parse_time(ts)
                    if abs((curr_dt - prev_dt).total_seconds()) <= 60.0:
                        merged_assigned = max(int(existing["unverified_assigned"] or 0), assigned_int)
                        self._conn.execute(
                            """
                            UPDATE verification_join_state
                            SET unverified_assigned = ?, updated_at = ?
                            WHERE guild_id = ? AND discord_user_id = ?
                            """,
                            (merged_assigned, ts, gid, uid),
                        )
                        self._conn.commit()
                        return {
                            "recorded": False,
                            "reason": "duplicate_join",
                            "join_count": int(existing["join_count"] or 1),
                        }
                except ValueError:
                    pass

            is_rejoin = existing is not None
            new_join_count = (int(existing["join_count"] or 0) + 1) if existing is not None else 1
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO verification_join_state (
                        guild_id,
                        discord_user_id,
                        first_joined_at,
                        last_joined_at,
                        join_count,
                        unverified_assigned,
                        verified_at,
                        left_unverified_at,
                        status,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, 1, ?, NULL, NULL, 'unverified', ?)
                    """,
                    (gid, uid, ts, ts, assigned_int, ts),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE verification_join_state
                    SET last_joined_at = ?,
                        join_count = ?,
                        unverified_assigned = ?,
                        left_unverified_at = NULL,
                        status = 'unverified',
                        updated_at = ?
                    WHERE guild_id = ? AND discord_user_id = ?
                    """,
                    (ts, new_join_count, assigned_int, ts, gid, uid),
                )
            cur = self._conn.execute(
                """
                INSERT INTO verification_funnel_events (
                    guild_id,
                    event_type,
                    discord_user_id,
                    unverified_assigned,
                    detail,
                    created_at
                )
                VALUES (?, 'member_joined', ?, ?, ?, ?)
                """,
                (gid, uid, assigned_int, "rejoin" if is_rejoin else "", ts),
            )
            event_id = int(cur.lastrowid or 0)
            self._conn.commit()
        return {
            "recorded": True,
            "id": event_id,
            "event_type": "member_joined",
            "guild_id": gid,
            "discord_user_id": uid,
            "rejoin": is_rejoin,
            "join_count": new_join_count,
            "unverified_assigned": bool(assigned_int),
            "created_at": ts,
        }

    def record_verification_member_leave(
        self,
        guild_id: str,
        discord_user_id: str,
        *,
        left_at: str | datetime | None = None,
    ) -> dict[str, object]:
        """Record when a tracked unverified joiner leaves the server before verifying."""
        gid = str(guild_id or "").strip()
        uid = str(discord_user_id or "").strip()
        if not is_discord_id(gid) or not is_discord_id(uid):
            raise ValueError("Invalid Discord guild or user ID")
        ts = self._normalize_funnel_ts(left_at)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT status, unverified_assigned
                FROM verification_join_state
                WHERE guild_id = ? AND discord_user_id = ?
                """,
                (gid, uid),
            ).fetchone()
            if row is None:
                return {"recorded": False, "reason": "untracked"}
            status = str(row["status"] or "")
            if status != "unverified":
                return {"recorded": False, "reason": f"status_{status}"}
            verified_row = self._conn.execute(
                "SELECT verified_at FROM verified_members WHERE discord_user_id = ?",
                (uid,),
            ).fetchone()
            if verified_row is not None and str(verified_row["verified_at"] or "").strip():
                self._conn.execute(
                    """
                    UPDATE verification_join_state
                    SET status = 'verified',
                        verified_at = COALESCE(NULLIF(verified_at, ''), ?),
                        left_unverified_at = NULL,
                        updated_at = ?
                    WHERE guild_id = ? AND discord_user_id = ?
                    """,
                    (str(verified_row["verified_at"]).strip(), ts, gid, uid),
                )
                self._conn.commit()
                return {"recorded": False, "reason": "already_verified"}

            assigned_int = int(row["unverified_assigned"] or 0)
            self._conn.execute(
                """
                UPDATE verification_join_state
                SET status = 'left_unverified',
                    left_unverified_at = ?,
                    updated_at = ?
                WHERE guild_id = ? AND discord_user_id = ?
                """,
                (ts, ts, gid, uid),
            )
            cur = self._conn.execute(
                """
                INSERT INTO verification_funnel_events (
                    guild_id,
                    event_type,
                    discord_user_id,
                    unverified_assigned,
                    detail,
                    created_at
                )
                VALUES (?, 'member_left_unverified', ?, ?, '', ?)
                """,
                (gid, uid, assigned_int, ts),
            )
            event_id = int(cur.lastrowid or 0)
            self._conn.commit()
        return {
            "recorded": True,
            "id": event_id,
            "event_type": "member_left_unverified",
            "guild_id": gid,
            "discord_user_id": uid,
            "created_at": ts,
        }

    def record_verification_funnel_event(
        self,
        event_type: str,
        *,
        guild_id: str = "",
        detail: str = "",
        created_at: str | datetime | None = None,
        session_id: str = "",
        discord_user_id: str = "",
    ) -> dict[str, object]:
        """Record an OAuth verification funnel event (no tokens, codes, IPs, or PII)."""
        clean_type = str(event_type or "").strip().lower()
        if clean_type not in {"verify_started", "verify_denied", "verify_error"}:
            raise ValueError(
                "event_type must be one of verify_started, verify_denied, verify_error"
            )
        gid = str(guild_id or "").strip()
        if gid and not is_discord_id(gid):
            raise ValueError("Invalid Discord guild ID")
        uid = str(discord_user_id or "").strip()
        if uid and not is_discord_id(uid):
            raise ValueError("Invalid Discord user ID")
        clean_sid = _sanitize_verification_session_id(session_id)
        clean_detail = _sanitize_verification_detail(detail)
        ts = self._normalize_funnel_ts(created_at)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO verification_funnel_events (
                    guild_id,
                    event_type,
                    discord_user_id,
                    session_id,
                    unverified_assigned,
                    detail,
                    created_at
                )
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (gid, clean_type, uid, clean_sid, clean_detail, ts),
            )
            if clean_sid and uid:
                self._conn.execute(
                    """
                    UPDATE verification_funnel_events
                    SET discord_user_id = ?
                    WHERE session_id = ?
                      AND discord_user_id = ''
                      AND (? = '' OR guild_id = ? OR guild_id = '')
                    """,
                    (uid, clean_sid, gid, gid),
                )
            event_id = int(cur.lastrowid or 0)
            self._conn.commit()
        return {
            "id": event_id,
            "event_type": clean_type,
            "guild_id": gid,
            "discord_user_id": uid,
            "session_id": clean_sid,
            "detail": clean_detail,
            "created_at": ts,
        }

    def verification_funnel_events_list(
        self,
        *,
        guild_id: str = "",
        start_iso: str | None = None,
        end_iso: str | None = None,
    ) -> list[dict[str, object]]:
        """Read verification funnel events for metrics aggregation."""
        clauses: list[str] = []
        params: list[object] = []
        gid = str(guild_id or "").strip()
        if gid:
            clauses.append("guild_id = ?")
            params.append(gid)
        if start_iso:
            clauses.append("created_at >= ?")
            params.append(start_iso)
        if end_iso:
            clauses.append("created_at < ?")
            params.append(end_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT event_type, discord_user_id, session_id, unverified_assigned, detail, created_at
                FROM verification_funnel_events
                {where}
                ORDER BY created_at ASC, id ASC
                """,
                params,
            ).fetchall()
        return [
            {
                "event_type": str(row["event_type"]),
                "discord_user_id": str(row["discord_user_id"] or ""),
                "session_id": str(row["session_id"] or ""),
                "unverified_assigned": bool(row["unverified_assigned"]),
                "detail": str(row["detail"] or ""),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def verification_join_cohort_rows(
        self,
        *,
        guild_id: str = "",
        start_iso: str | None = None,
        end_iso: str | None = None,
    ) -> list[dict[str, object]]:
        """Read tracked joiners with their joined verified_members status for cohort metrics."""
        clauses: list[str] = []
        params: list[object] = []
        gid = str(guild_id or "").strip()
        if gid:
            clauses.append("vjs.guild_id = ?")
            params.append(gid)
        if start_iso:
            clauses.append("vjs.last_joined_at >= ?")
            params.append(start_iso)
        if end_iso:
            clauses.append("vjs.last_joined_at < ?")
            params.append(end_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    vjs.guild_id,
                    vjs.discord_user_id,
                    vjs.first_joined_at,
                    vjs.last_joined_at,
                    vjs.join_count,
                    vjs.unverified_assigned,
                    vjs.verified_at AS state_verified_at,
                    vjs.left_unverified_at,
                    vjs.status,
                    vm.verified_at AS member_verified_at
                FROM verification_join_state vjs
                LEFT JOIN verified_members vm
                    ON vm.discord_user_id = vjs.discord_user_id
                {where}
                ORDER BY vjs.last_joined_at ASC, vjs.discord_user_id ASC
                """,
                params,
            ).fetchall()
        return [
            {
                "guild_id": str(row["guild_id"] or ""),
                "discord_user_id": str(row["discord_user_id"] or ""),
                "first_joined_at": str(row["first_joined_at"] or ""),
                "last_joined_at": str(row["last_joined_at"] or ""),
                "join_count": int(row["join_count"] or 1),
                "unverified_assigned": bool(row["unverified_assigned"]),
                "state_verified_at": str(row["state_verified_at"] or ""),
                "left_unverified_at": str(row["left_unverified_at"] or ""),
                "status": str(row["status"] or "unverified"),
                "member_verified_at": str(row["member_verified_at"] or ""),
            }
            for row in rows
        ]

    def verification_tracked_user_ids(
        self,
        user_ids: list[str],
        *,
        guild_id: str = "",
    ) -> dict[str, str]:
        """Return ``{discord_user_id: last_joined_at}`` for users tracked in ``verification_join_state``."""
        clean_ids = sorted({str(uid).strip() for uid in user_ids if is_discord_id(str(uid).strip())})
        if not clean_ids:
            return {}
        gid = str(guild_id or "").strip()
        tracked: dict[str, str] = {}
        with self._lock:
            for offset in range(0, len(clean_ids), 400):
                batch = clean_ids[offset : offset + 400]
                placeholders = ",".join("?" for _ in batch)
                if gid:
                    rows = self._conn.execute(
                        f"""
                        SELECT discord_user_id, last_joined_at
                        FROM verification_join_state
                        WHERE guild_id = ?
                          AND discord_user_id IN ({placeholders})
                        """,
                        [gid, *batch],
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        f"""
                        SELECT discord_user_id, last_joined_at
                        FROM verification_join_state
                        WHERE discord_user_id IN ({placeholders})
                        """,
                        batch,
                    ).fetchall()
                for row in rows:
                    uid = str(row["discord_user_id"])
                    ts = str(row["last_joined_at"] or "").strip()
                    if uid not in tracked or ts > tracked[uid]:
                        tracked[uid] = ts
        return tracked

    def verified_members_timestamps(
        self,
        *,
        guild_id: str = "",
        start_iso: str | None = None,
        end_iso: str | None = None,
    ) -> list[dict[str, str]]:
        """Read ``(discord_user_id, verified_at)`` rows from ``verified_members``."""
        clauses: list[str] = ["verified_at != ''"]
        params: list[object] = []
        gid = str(guild_id or "").strip()
        if gid:
            clauses.append("guild_id = ?")
            params.append(gid)
        if start_iso:
            clauses.append("verified_at >= ?")
            params.append(start_iso)
        if end_iso:
            clauses.append("verified_at < ?")
            params.append(end_iso)
        where = f"WHERE {' AND '.join(clauses)}"
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT discord_user_id, verified_at
                FROM verified_members
                {where}
                ORDER BY verified_at ASC
                """,
                params,
            ).fetchall()
        return [
            {
                "discord_user_id": str(row["discord_user_id"]),
                "verified_at": str(row["verified_at"]),
            }
            for row in rows
        ]

    def verification_join_timestamps_for_users(
        self,
        user_ids: list[str],
        *,
        guild_id: str = "",
    ) -> dict[str, list[str]]:
        """Return recorded join timestamps for ``user_ids`` (for time-to-verify math)."""
        clean_ids = sorted({str(uid).strip() for uid in user_ids if is_discord_id(str(uid).strip())})
        if not clean_ids:
            return {}
        gid = str(guild_id or "").strip()
        grouped: dict[str, list[str]] = {}
        with self._lock:
            for offset in range(0, len(clean_ids), 400):
                batch = clean_ids[offset : offset + 400]
                placeholders = ",".join("?" for _ in batch)
                if gid:
                    ev_rows = self._conn.execute(
                        f"""
                        SELECT discord_user_id, created_at
                        FROM verification_funnel_events
                        WHERE event_type = 'member_joined'
                          AND guild_id = ?
                          AND discord_user_id IN ({placeholders})
                        """,
                        [gid, *batch],
                    ).fetchall()
                    state_rows = self._conn.execute(
                        f"""
                        SELECT discord_user_id, first_joined_at, last_joined_at
                        FROM verification_join_state
                        WHERE guild_id = ?
                          AND discord_user_id IN ({placeholders})
                        """,
                        [gid, *batch],
                    ).fetchall()
                else:
                    ev_rows = self._conn.execute(
                        f"""
                        SELECT discord_user_id, created_at
                        FROM verification_funnel_events
                        WHERE event_type = 'member_joined'
                          AND discord_user_id IN ({placeholders})
                        """,
                        batch,
                    ).fetchall()
                    state_rows = self._conn.execute(
                        f"""
                        SELECT discord_user_id, first_joined_at, last_joined_at
                        FROM verification_join_state
                        WHERE discord_user_id IN ({placeholders})
                        """,
                        batch,
                    ).fetchall()
                for row in ev_rows:
                    uid = str(row["discord_user_id"])
                    ts = str(row["created_at"] or "").strip()
                    if ts:
                        grouped.setdefault(uid, []).append(ts)
                for row in state_rows:
                    uid = str(row["discord_user_id"])
                    for col in ("first_joined_at", "last_joined_at"):
                        ts = str(row[col] or "").strip()
                        if ts:
                            grouped.setdefault(uid, []).append(ts)
        return grouped

    def count_still_unverified_members(
        self,
        *,
        guild_id: str = "",
        start_iso: str | None = None,
        end_iso: str | None = None,
    ) -> int:
        """Count tracked joiners currently unverified (in guild, not in verified_members)."""
        clauses = [
            "vjs.status = 'unverified'",
            "NOT EXISTS (SELECT 1 FROM verified_members vm WHERE vm.discord_user_id = vjs.discord_user_id)",
        ]
        params: list[object] = []
        gid = str(guild_id or "").strip()
        if gid:
            clauses.append("vjs.guild_id = ?")
            params.append(gid)
        if start_iso:
            clauses.append("vjs.last_joined_at >= ?")
            params.append(start_iso)
        if end_iso:
            clauses.append("vjs.last_joined_at < ?")
            params.append(end_iso)
        sql = f"""
            SELECT COUNT(*) AS cnt
            FROM verification_join_state vjs
            WHERE {' AND '.join(clauses)}
        """
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return int(row["cnt"] or 0) if row is not None else 0

    def spam_strike_count(self, guild_id: str, user_id: str) -> int:
        """Return total recorded spam strikes for ``user_id`` in ``guild_id``."""
        gid = str(guild_id or "").strip()
        uid = str(user_id or "").strip()
        if not is_discord_id(gid) or not is_discord_id(uid):
            raise ValueError("Invalid Discord guild or user ID")
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM spam_strikes WHERE guild_id = ? AND user_id = ?",
                (gid, uid),
            ).fetchone()
        return int(row["cnt"] or 0) if row is not None else 0

    def record_spam_strike(
        self,
        *,
        guild_id: str,
        user_id: str,
        channel_id: str,
        message_id: str,
        category: str,
        reason: str = "",
        max_warnings: int = 3,
        action_taken: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, object]:
        """Atomically record one spam strike and return its id, updated strike_count, and action."""
        gid = str(guild_id or "").strip()
        uid = str(user_id or "").strip()
        cid = str(channel_id or "").strip()
        mid = str(message_id or "").strip()
        if not (is_discord_id(gid) and is_discord_id(uid) and is_discord_id(cid) and is_discord_id(mid)):
            raise ValueError("Spam strike requires valid Discord IDs")
        clean_category = re.sub(r"[^a-z0-9_.-]+", "_", str(category or "solicitation").strip().lower())[:40] or "solicitation"
        clean_reason = _sanitize_spam_reason(reason)
        timestamp = created_at or iso(datetime.now(UTC))
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT id, action_taken FROM spam_strikes WHERE guild_id = ? AND message_id = ?",
                (gid, mid),
            ).fetchone()
            if existing is not None:
                count_row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM spam_strikes WHERE guild_id = ? AND user_id = ?",
                    (gid, uid),
                ).fetchone()
                return {
                    "id": int(existing["id"]),
                    "strike_count": int(count_row["cnt"] or 0) if count_row is not None else 0,
                    "action_taken": str(existing["action_taken"] or ""),
                    "inserted": False,
                }
            count_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM spam_strikes WHERE guild_id = ? AND user_id = ?",
                (gid, uid),
            ).fetchone()
            next_count = (int(count_row["cnt"] or 0) if count_row is not None else 0) + 1
            resolved_action = (
                str(action_taken).strip()[:40]
                if action_taken
                else ("warn" if next_count <= int(max_warnings) else "kick")
            )
            cursor = self._conn.execute(
                """
                INSERT INTO spam_strikes (
                    guild_id, user_id, channel_id, message_id,
                    category, reason, action_taken, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (gid, uid, cid, mid, clean_category, clean_reason, resolved_action, timestamp),
            )
            strike_id = int(cursor.lastrowid or 0)
        return {
            "id": strike_id,
            "strike_count": next_count,
            "action_taken": resolved_action,
            "inserted": True,
        }

    def update_spam_strike_action(self, strike_id: int, action_taken: str) -> None:
        """Update ``action_taken`` for a recorded spam strike (e.g. when a kick fails due to permissions)."""
        if isinstance(strike_id, bool) or not isinstance(strike_id, int) or strike_id <= 0:
            raise ValueError("Invalid spam strike ID")
        clean_action = re.sub(r"[^a-z0-9_.-]+", "_", str(action_taken or "").strip().lower())[:40]
        if not clean_action:
            raise ValueError("action_taken must not be empty")
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE spam_strikes SET action_taken = ? WHERE id = ?",
                (clean_action, strike_id),
            )

    def list_spam_strikes(
        self,
        guild_id: str,
        user_id: str,
        *,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        """Return recorded spam strikes for ``user_id`` in ``guild_id``, oldest first."""
        gid = str(guild_id or "").strip()
        uid = str(user_id or "").strip()
        if not is_discord_id(gid) or not is_discord_id(uid):
            raise ValueError("Invalid Discord guild or user ID")
        bounded = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, guild_id, user_id, channel_id, message_id,
                       category, reason, action_taken, created_at
                FROM spam_strikes
                WHERE guild_id = ? AND user_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (gid, uid, bounded),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "guild_id": str(row["guild_id"]),
                "user_id": str(row["user_id"]),
                "channel_id": str(row["channel_id"]),
                "message_id": str(row["message_id"]),
                "category": str(row["category"]),
                "reason": str(row["reason"]),
                "action_taken": str(row["action_taken"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    @staticmethod
    def _review_key(repository: str, number: int) -> None:
        if not _REPO.fullmatch(repository) or not isinstance(number, int) or number <= 0:
            raise ValueError("Invalid pull request")


_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CLAIM_FORBIDDEN = ("@everyone", "@here", "<@")


def _sanitize_spam_reason(raw: object, *, limit: int = 200) -> str:
    """Sanitize and bound a spam strike reason before persisting to SQLite."""
    from aria.pr_review.review_agent import redact
    from aria.pr_review.reviews import discord_safe

    text = redact(discord_safe(str(raw or "")))
    text = "".join(ch if ord(ch) >= 32 else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


_VERIFICATION_DETAIL_CLEAN = re.compile(r"[^a-z0-9_.-]+")
_VERIFICATION_SESSION_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")


def _sanitize_verification_session_id(raw: object) -> str:
    """Validate an opaque random hex verification session ID (returns '' if invalid)."""
    text = str(raw or "").strip().lower()
    if _VERIFICATION_SESSION_ID_RE.fullmatch(text):
        return text
    return ""


def _sanitize_verification_detail(raw: object, *, limit: int = 64) -> str:
    """Sanitize a funnel event detail code to a short safe slug (zero tokens/PII)."""
    from aria.pr_review.reviews import redact_secrets

    text = redact_secrets(str(raw or "")).strip().lower()
    if not text:
        return ""
    slug = _VERIFICATION_DETAIL_CLEAN.sub("_", text).strip("_.-")
    return slug[:limit]


def _optional_non_negative_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def normalize_claim_name(raw: object) -> str:
    """Validate a maintainer pickup name. Raises ValueError when it is unusable."""
    text = " ".join(str(raw or "").split())
    if not text or len(text) > 40:
        raise ValueError("Claim name must be 1-40 characters")
    if text.casefold() == "unclaimed":
        raise ValueError("Claim name cannot be Unclaimed")
    lowered = text.casefold()
    if any(token in lowered for token in _CLAIM_FORBIDDEN) or any(ord(ch) < 32 for ch in text):
        raise ValueError("Claim name cannot mention a role or everyone")
    for ch in text:
        if ch.isalnum() or ch in " ._'()-":
            continue
        raise ValueError("Claim name has unsupported characters")
    return text


def normalize_optional_claim_name(raw: object, *, field_name: str = "Name") -> str:
    """Validate an optional assignee/maintainer name, allowing empty string to clear."""
    if raw is None:
        return ""
    text = " ".join(str(raw).split())
    if not text:
        return ""
    try:
        return normalize_claim_name(text)
    except ValueError as err:
        raise ValueError(str(err).replace("Claim name", field_name)) from err


def normalize_todo_stage(raw: object, *, allow_empty: bool = False) -> str:
    """Validate a Kanban board stage."""
    text = str(raw or "").strip().lower()
    if not text and allow_empty:
        return ""
    if text not in VALID_TODO_STAGES:
        raise ValueError(f"Stage must be one of: {', '.join(VALID_TODO_STAGES)}")
    return text


def normalize_todo_notes(raw: object, *, limit: int = TODO_CARD_NOTES_MAX_CHARS) -> str:
    """Normalize and bound handoff/test notes (preserving line breaks, stripping control chars)."""
    if raw is None:
        return ""
    text = str(raw).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "".join(ch for ch in text if ch == "\n" or ord(ch) >= 32)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > limit:
        raise ValueError(f"Notes must be at most {limit} characters")
    return cleaned


def _lesson_dict(row: sqlite3.Row) -> dict:
    raw_ev = row["evidence"]
    try:
        evidence = json.loads(raw_ev) if raw_ev else []
    except json.JSONDecodeError:
        evidence = []
    return {
        "id": row["id"],
        "scope": row["scope"],
        "path_glob": row["path_glob"],
        "rule": row["rule"],
        "evidence": evidence if isinstance(evidence, list) else [],
        "source_pr": row["source_pr"],
        "status": row["status"],
        "created_at": row["created_at"],
        "promoted_at": row["promoted_at"],
        "eval_baseline": row["eval_baseline"],
        "eval_candidate": row["eval_candidate"],
        "version": int(row["version"] or 1),
        "retired_at": row["retired_at"],
        "retired_reason": row["retired_reason"],
    }


def _pull_dict(row: sqlite3.Row) -> dict:
    keys = row.keys()
    return {
        "repository": row["repository"],
        "number": row["number"],
        "github_user_id": row["github_user_id"],
        "github_login": row["github_login"],
        "merged_at": row["merged_at"],
        "title": row["title"],
        "labels": json.loads(row["labels_json"]),
        "files": json.loads(row["files_json"]),
        "shoutout_at": row["shoutout_at"],
        "invite_commented_at": row["invite_commented_at"],
        "is_coauthor": bool(row["is_coauthor"]) if "is_coauthor" in keys else False,
    }
