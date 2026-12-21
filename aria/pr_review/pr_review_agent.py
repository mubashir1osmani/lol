"""PR Review Agent (``pr_review_agent``).

Dedicated top-level OpenInference ``AGENT`` module owning everything review-related:
- PR review message handling & classifier (``pr_review_classifier`` child span)
- Review thread creation and multi-turn SDK review against
  ``review_standards/LITELLM_STANDARDS.md`` with root-cause analysis and
  actionable suggestions
- Thread follow-up Q&A and ``/recheck`` triggers
- Contributor PR board / backlog sync
- PR lifecycle tracking on review threads until the PR is merged AND included
  in a LiteLLM release, posting concise status updates to the thread
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta

from aria.core.api import (
    fetch_pull_request,
    fetch_recent_releases,
    fetch_release_compare,
    fetch_release_entries,
    post_message,
)
from aria.core.config import Config, is_discord_id
from aria.integrations.releases import release_url
from aria.pr_review.release_watch import (
    filter_stable_releases,
    find_pr_in_stable_releases,
    is_stable_release,
    is_stable_release_tag,
)
from aria.pr_review.review_agent import (
    AgentResult,
    TOOLS,
    build_system_prompt,
    run_review_session,
)
from aria.pr_review.review_feedback import maybe_capture_thread_feedback
from aria.pr_review.review_planner import MAX_PRS_PER_PLAN
from aria.pr_review.review_recheck import poll_review_thread_commits, recheck_pr_issues
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.core.tracing import (
    AGENT_PR_REVIEW,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    agent_span,
    child_span,
    discord_source_url,
    make_run_session_id,
    truncate_source_title,
)

AGENT_NAME = AGENT_PR_REVIEW
PROMPT = build_system_prompt()


def build_prompt(standards: str | None = None) -> str:
    """Return the PR review agent system prompt backed by LITELLM_STANDARDS.md."""
    return build_system_prompt(standards)


def handle_routed_message(
    config: Config,
    store: Store,
    channel_id: str,
    message: dict,
    *,
    route_info: dict | None = None,
    plan_complete_fn=None,
    compose_complete_fn=None,
    snapshot_fetcher=None,
) -> None:
    """Entry point for a Discord channel message routed to ``pr_review_agent``."""
    from aria.pr_review.review_job import handle_review_channel_message
    from aria.pr_review.review_llm import cost_tracking_scope

    text = str(message.get("content") or "")
    message_id = str(message.get("id") or "")
    guild_id = str(message.get("guild_id") or getattr(config, "discord_guild_id", None) or "")
    author_id = str((message.get("author") or {}).get("id") or "")
    route_prs = [int(n) for n in (route_info.get("pr_numbers") or ()) if str(n).isdigit()] if isinstance(route_info, dict) else []
    session_id = (
        f"{AGENT_NAME}:{channel_id}:{message_id}"
        if message_id
        else make_run_session_id(f"{AGENT_NAME}:{channel_id}")
    )
    tags = [f"channel:{channel_id}"] + [f"pr:{n}" for n in route_prs[:MAX_PRS_PER_PLAN]]
    meta = {
        "repository": config.github_repository,
        "channel_id": str(channel_id),
        "message_id": message_id,
        "pr_numbers": route_prs,
    }
    with agent_span(
        AGENT_NAME,
        session_id=session_id,
        input_value={"channel_id": str(channel_id), "message_id": message_id, "content": text[:800]},
        attributes={
            "discord.channel_id": str(channel_id),
            "discord.message_id": message_id,
            "pr.repository": config.github_repository,
            "review.pr_numbers": route_prs,
        },
        source_type="discord",
        source_url=discord_source_url(guild_id, channel_id, message_id),
        source_title=truncate_source_title(text, fallback=f"PR review request in #{channel_id}"),
        user_id=author_id or None,
        metadata=meta,
        tags=tags,
    ) as span:
        # Session-level accumulator only (budget_usd=0.0): each PR gets its own per-PR budget cap.
        with cost_tracking_scope(0.0, reuse_existing=False) as cost_tracker:
            if route_info is not None:
                route_input = route_info.get("router_input") if isinstance(route_info.get("router_input"), dict) else {
                    "channel_id": str(channel_id),
                    "content": text[:500],
                }
                route_output = {k: v for k, v in route_info.items() if k != "router_input"}
                with child_span(
                    "route_message",
                    kind=OPENINFERENCE_SPAN_KIND_CHAIN,
                    input_value=route_input,
                    attributes={
                        "router.target": AGENT_NAME,
                        "router.intent": str(route_info.get("intent") or "pr_review"),
                        "router.confidence": route_info.get("confidence"),
                        "router.complexity_score": route_info.get("complexity_score"),
                        "router.tier": str(route_info.get("tier") or ""),
                        "router.reason": str(route_info.get("reason") or ""),
                        "router.source": str(route_info.get("source") or ""),
                        "router.pr_numbers": list(route_info.get("pr_numbers") or ()),
                    },
                ) as router_span:
                    router_span.set_output(route_output)
            outcome = handle_review_channel_message(
                config,
                store,
                channel_id,
                message,
                plan_complete_fn=plan_complete_fn,
                compose_complete_fn=compose_complete_fn,
                snapshot_fetcher=snapshot_fetcher,
            )
            if cost_tracker.llm_calls > 0 or cost_tracker.sandbox_runs > 0:
                span.set_attributes(cost_tracker.span_attributes())
            span.set_output(outcome or {"handled": True})


def handle_thread_followup(config: Config, store: Store, message: dict) -> None:
    """Entry point for a follow-up or recheck message inside an existing review thread."""
    from aria.pr_review.review_job import (
        handle_thread_message,
        handle_untracked_thread_message,
        resolve_thread_review_records,
    )
    from aria.pr_review.review_llm import cost_tracking_scope
    from aria.pr_review.reviews import thread_message_skip_reason

    channel_id = str(message.get("channel_id") or "")
    author = message.get("author") or {}
    if not config.pr_review_enabled or author.get("bot") or message.get("webhook_id"):
        return
    try:
        maybe_capture_thread_feedback(config, store, message)
    except Exception:
        logging.debug("Thread feedback capture failed; continuing", exc_info=True)
    skip_reason = thread_message_skip_reason(config, message)
    if skip_reason:
        logging.info(
            "Skipping message in thread %s (%s)",
            channel_id or "unknown",
            skip_reason,
        )
        return
    records = resolve_thread_review_records(config, store, message)
    if not records:
        handle_untracked_thread_message(config, store, message)
        return
    numbers = [int(rec["number"]) for rec in records]
    primary = numbers[0]
    text = str(message.get("content") or "")
    guild_id = str(message.get("guild_id") or getattr(config, "discord_guild_id", None) or "")
    message_id = str(message.get("id") or "")
    author_id = str(author.get("id") or "")
    session_id = (
        f"{AGENT_NAME}:{config.github_repository}#{primary}:{message_id}"
        if message_id
        else make_run_session_id(f"{AGENT_NAME}:{config.github_repository}#{primary}")
    )
    tags = [f"channel:{channel_id}", "mode:followup"] + [f"pr:{n}" for n in numbers[:MAX_PRS_PER_PLAN]]
    meta = {
        "repository": config.github_repository,
        "pr_numbers": numbers,
        "thread_id": channel_id,
        "message_id": message_id,
    }
    with agent_span(
        AGENT_NAME,
        session_id=session_id,
        input_value={
            "repository": config.github_repository,
            "pr_numbers": numbers,
            "thread_id": channel_id,
            "content": text[:800],
        },
        attributes={
            "pr.repository": config.github_repository,
            "pr.number": primary,
            "review.pr_numbers": numbers,
            "discord.thread_id": channel_id,
            "review.mode": "followup",
        },
        source_type="discord",
        source_url=discord_source_url(guild_id, channel_id, message_id),
        source_title=truncate_source_title(text, fallback=f"PR #{primary} review thread"),
        user_id=author_id or None,
        metadata=meta,
        tags=tags,
    ) as span:
        # Session-level accumulator only (budget_usd=0.0): each PR gets its own per-PR budget cap.
        with cost_tracking_scope(0.0, reuse_existing=False) as cost_tracker:
            handle_thread_message(config, store, message)
            if cost_tracker.llm_calls > 0 or cost_tracker.sandbox_runs > 0:
                span.set_attributes(cost_tracker.span_attributes())
            span.set_output({"thread_id": channel_id, "pr_numbers": numbers})


def run_review(
    config: Config,
    store: Store,
    number: int,
    thread_id: str,
    *,
    mode: str = "review",
    history: str = "",
) -> AgentResult:
    """Run one PR review or follow-up session inside the ``pr_review_agent`` span."""
    return run_review_session(config, store, number, thread_id, mode=mode, history=history)


def sync_board(config: Config, store: Store, **kwargs) -> dict:
    """Synchronize tracked PRs with the GitHub Projects v2 contributor PR board."""
    from aria.integrations.pr_board import sync_pr_board

    return sync_pr_board(config, store, **kwargs)


def _pr_mentioned_in_text(text: str, repository: str, number: int) -> bool:
    if not text:
        return False
    repo_esc = re.escape(repository)
    patterns = (
        rf"https://github\.com/{repo_esc}/pull/{number}\b",
        rf"(?<![0-9A-Za-z_])#{number}\b",
        rf"\bpull/{number}\b",
    )
    return any(re.search(pat, text, re.IGNORECASE) for pat in patterns)


def _find_pr_in_github_releases(
    releases: list[dict],
    repository: str,
    number: int,
    merged_at: datetime | None,
) -> tuple[str, str] | None:
    """Return ``(tag_name, html_url)`` if any stable GitHub release after merge references ``#number``."""
    cutoff = merged_at - timedelta(days=1) if merged_at is not None else None
    for rel in releases:
        if not is_stable_release(rel):
            continue
        published_raw = str(rel.get("published_at") or rel.get("created_at") or "")
        if cutoff is not None and published_raw:
            try:
                if parse_time(published_raw) < cutoff:
                    continue
            except ValueError:
                pass
        body = str(rel.get("body") or "")
        name = str(rel.get("name") or "")
        tag = str(rel.get("tag_name") or name).strip()
        if not tag:
            continue
        if _pr_mentioned_in_text(body, repository, number) or _pr_mentioned_in_text(name, repository, number):
            url = str(rel.get("html_url") or "").strip()
            if not url:
                url = f"https://github.com/{repository}/releases/tag/{tag}"
            return tag, url
    return None


def _find_pr_in_docs_releases(
    entries: dict,
    repository: str,
    number: int,
    merged_at: datetime | None,
    *,
    release_prs_fetcher,
    page_cache: dict[str, list[int]],
) -> tuple[str, str] | None:
    """Check official docs.litellm.ai release notes pages for ``number`` (stable releases only)."""
    if not isinstance(entries, dict):
        return None
    cutoff_date = (merged_at - timedelta(days=1)).date() if merged_at is not None else None
    # Inspect newest release notes first (capped to keep polling light).
    sorted_items = sorted(entries.items(), reverse=True)[:10]
    for date_key, url in sorted_items:
        if not isinstance(url, str) or release_url(url) != url:
            continue
        tag_slug = url.rstrip("/").rsplit("/", 1)[-1] or str(date_key)
        if not is_stable_release_tag(tag_slug):
            continue
        if cutoff_date is not None and isinstance(date_key, str):
            try:
                if datetime.fromisoformat(date_key).date() < cutoff_date:
                    continue
            except ValueError:
                pass
        if url not in page_cache:
            try:
                page_cache[url] = list(release_prs_fetcher(url, repository))
            except Exception as error:
                logging.debug("Could not read docs release page %s: %s", url, error)
                page_cache[url] = []
        if number in page_cache[url]:
            return tag_slug, url
    return None


def _default_release_prs_fetcher(url: str, repository: str) -> list[int]:
    from aria.core.api import conditional_get
    from aria.integrations.releases import parse_new_contributors

    html = conditional_get(url, {}).decode("utf-8", errors="replace")
    found = set(parse_new_contributors(html, repository))
    repo_esc = re.escape(repository)
    for match in re.finditer(rf"https://github\.com/{repo_esc}/pull/([1-9][0-9]*)\b", html, re.IGNORECASE):
        found.add(int(match.group(1)))
    return sorted(found)


def poll_review_thread_lifecycle(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    pull_fetcher=None,
    release_entries_fetcher=None,
    release_prs_fetcher=None,
    github_releases_fetcher=None,
    release_compare_fetcher=None,
    message_poster=None,
) -> dict:
    """Watch reviewed PR threads and on-demand release watches until PRs ship in a stable LiteLLM release.

    For reviewed PR threads: only posts about PRs Aria actually reviewed in that thread,
    skips PRs that were already merged when first tracked, collapses simultaneous merge +
    release into one natural message, and stops tracking PRs closed without merging.

    For on-demand ``release_watches``: tracks any requested PR (open or merged), fetches
    ``/releases?per_page=30`` once per poll via ETag-cached ``conditional_get``, filters
    to stable releases only, runs one cached ``compare(prev_stable_tag...new_stable_tag)``
    per new stable tag, and falls back to commit-ancestry checks for backports.
    """
    summary = {
        "checked": 0,
        "merged_updates": 0,
        "release_updates": 0,
        "combined_updates": 0,
        "closed_unmerged": 0,
        "skipped_pre_merged": 0,
        "watch_checked": 0,
        "watch_release_updates": 0,
    }
    if not config.pr_review_enabled:
        return summary

    threads = store.active_lifecycle_review_threads(config.github_repository)
    watches = store.list_pending_release_watches(config.github_repository)
    if not threads and not watches:
        return summary

    moment = now or datetime.now(UTC)
    now_iso = iso(moment)
    token = config.effective_github_token
    fetch_pr = pull_fetcher or (lambda repo, num: fetch_pull_request(repo, num, token))
    fetch_entries = release_entries_fetcher or fetch_release_entries
    fetch_rel_prs = release_prs_fetcher or _default_release_prs_fetcher
    fetch_gh_rels = github_releases_fetcher or (lambda repo: fetch_recent_releases(repo, token, limit=30))
    fetch_cmp = release_compare_fetcher or (
        lambda repo, base, head: fetch_release_compare(repo, base, head, token)
    )
    post = message_poster or (
        lambda tid, content: post_message(
            tid,
            config.discord_token,
            {"content": content, "allowed_mentions": {"parse": []}},
        )
    )

    gh_releases_loaded = False
    stable_releases: list[dict] = []
    docs_entries_loaded = False
    docs_entries: dict = {}
    docs_page_cache: dict[str, list[int]] = {}
    notified_in_tick: set[tuple[int, str]] = set()
    pending_watch_keys = {
        (int(w["pr_number"]), str(w["thread_id"]))
        for w in watches
        if is_discord_id(str(w.get("thread_id") or ""))
    }

    def _load_stable_releases() -> list[dict]:
        nonlocal gh_releases_loaded, stable_releases
        if not gh_releases_loaded:
            gh_releases_loaded = True
            try:
                raw_rels = list(fetch_gh_rels(config.github_repository) or [])
            except Exception as error:
                logging.debug("Could not fetch GitHub releases for lifecycle check: %s", error)
                raw_rels = []
            stable_releases = filter_stable_releases(raw_rels)
        return stable_releases

    for rec in threads:
        number = int(rec["number"])
        thread_id = str(rec["thread_id"])
        if not is_discord_id(thread_id):
            continue
        if not str(rec.get("last_reviewed_at") or "").strip():
            continue
        summary["checked"] += 1

        merged_at_str = rec.get("merged_at")
        merge_notified_at = rec.get("merge_notified_at")
        merge_sha = str(rec.get("merge_commit_sha") or "")
        created_at_str = str(rec.get("created_at") or "").strip()
        try:
            created_dt = parse_time(created_at_str) if created_at_str else None
        except ValueError:
            created_dt = None

        newly_detected_merge = False
        if not merged_at_str:
            try:
                pull = fetch_pr(config.github_repository, number)
            except Exception as error:
                logging.warning("Lifecycle poll could not fetch PR #%s: %s", number, error)
                continue
            if pull.get("merged"):
                raw_merged_at = str(pull.get("merged_at") or "").strip()
                merged_at_str = raw_merged_at or now_iso
                merge_sha = str(pull.get("merge_commit_sha") or "")
                try:
                    raw_merged_dt = parse_time(raw_merged_at) if raw_merged_at else None
                except ValueError:
                    raw_merged_dt = None
                if raw_merged_dt is not None and created_dt is not None and raw_merged_dt <= created_dt:
                    store.mark_review_thread_lifecycle_skipped(
                        config.github_repository,
                        number,
                        skipped_at=now_iso,
                        merged_at=merged_at_str,
                        merge_commit_sha=merge_sha,
                    )
                    summary["skipped_pre_merged"] += 1
                    continue
                newly_detected_merge = True
            elif str(pull.get("state") or "").lower() == "closed":
                store.mark_review_thread_closed_unmerged(
                    config.github_repository,
                    number,
                    closed_at=str(pull.get("closed_at") or now_iso),
                )
                summary["closed_unmerged"] += 1
                continue
            else:
                continue

        # PR is merged: check whether it has already landed in a stable LiteLLM release before posting
        # so merged + released collapse into a single natural message when both are true at once.
        try:
            merged_dt = parse_time(merged_at_str) if merged_at_str else None
        except ValueError:
            merged_dt = None

        if merged_dt is not None and created_dt is not None and merged_dt <= created_dt and not merge_notified_at:
            store.mark_review_thread_lifecycle_skipped(
                config.github_repository,
                number,
                skipped_at=now_iso,
                merged_at=merged_at_str,
                merge_commit_sha=merge_sha,
            )
            summary["skipped_pre_merged"] += 1
            continue

        found_release = find_pr_in_stable_releases(
            _load_stable_releases(),
            config.github_repository,
            number,
            merged_dt,
            merge_commit_sha=merge_sha,
            store=store,
            compare_fetcher=fetch_cmp,
            now_iso=now_iso,
        )

        if found_release is None:
            if not docs_entries_loaded:
                docs_entries_loaded = True
                try:
                    docs_entries = dict(fetch_entries() or {})
                except Exception as error:
                    logging.debug("Could not fetch docs.litellm.ai release index: %s", error)
                    docs_entries = {}
            found_release = _find_pr_in_docs_releases(
                docs_entries,
                config.github_repository,
                number,
                merged_dt,
                release_prs_fetcher=fetch_rel_prs,
                page_cache=docs_page_cache,
            )

        if found_release is not None:
            tag, rel_url = found_release
            if not merge_notified_at:
                note = f"#{number} is merged and shipped in {tag} ({rel_url})."
            else:
                note = f"#{number} shipped in {tag} ({rel_url})."
            try:
                post(thread_id, note)
                if newly_detected_merge or not merge_notified_at:
                    store.mark_review_thread_merged(
                        config.github_repository,
                        number,
                        merged_at=merged_at_str,
                        merge_commit_sha=merge_sha,
                        notified_at=now_iso,
                    )
                store.mark_review_thread_released(
                    config.github_repository,
                    number,
                    release_tag=tag,
                    release_url=rel_url,
                    notified_at=now_iso,
                )
                notified_in_tick.add((number, thread_id))
                if (number, thread_id) in pending_watch_keys:
                    store.mark_release_watch_notified(
                        config.github_repository,
                        number,
                        thread_id,
                        notified_tag=tag,
                        notified_at=now_iso,
                    )
                summary["release_updates"] += 1
                if not merge_notified_at:
                    summary["combined_updates"] += 1
            except Exception as error:
                logging.warning("Could not post release update for #%s to %s: %s", number, thread_id, error)
            continue

        if not merge_notified_at:
            thread_rows = store.review_threads_by_discord(thread_id)
            reviewed_in_thread = [r for r in thread_rows if str(r.get("last_reviewed_at") or "").strip()]
            if len(reviewed_in_thread) > 1:
                note = f"#{number} merged! It'll ship in the next release, I'll drop a note here when it's out."
            else:
                note = "Merged! It'll ship in the next release, I'll drop a note here when it's out."
            notified = None
            try:
                post(thread_id, note)
                notified = now_iso
                summary["merged_updates"] += 1
            except Exception as error:
                logging.warning("Could not post merge update for #%s to %s: %s", number, thread_id, error)
            store.mark_review_thread_merged(
                config.github_repository,
                number,
                merged_at=merged_at_str,
                merge_commit_sha=merge_sha,
                notified_at=notified,
            )

    # Check on-demand release_watches in one pass against the same cached stable releases.
    pr_cache_for_watches: dict[int, dict | None] = {}
    for watch in watches:
        pr_number = int(watch["pr_number"])
        thread_id = str(watch["thread_id"])
        if not is_discord_id(thread_id):
            continue
        if (pr_number, thread_id) in notified_in_tick:
            continue
        summary["watch_checked"] += 1

        merged_at_str = str(watch.get("merged_at") or "").strip()
        merge_sha = str(watch.get("merge_commit_sha") or "").strip()

        if not merged_at_str:
            if pr_number not in pr_cache_for_watches:
                try:
                    pr_cache_for_watches[pr_number] = fetch_pr(config.github_repository, pr_number)
                except Exception as error:
                    logging.warning("Release watch poll could not fetch PR #%s: %s", pr_number, error)
                    pr_cache_for_watches[pr_number] = None
            pull = pr_cache_for_watches[pr_number]
            if not isinstance(pull, dict) or not pull.get("merged"):
                continue
            merged_at_str = str(pull.get("merged_at") or "").strip() or now_iso
            merge_sha = str(pull.get("merge_commit_sha") or "").strip()
            store.update_release_watch_merge_info(
                config.github_repository,
                pr_number,
                thread_id,
                merge_commit_sha=merge_sha,
                merged_at=merged_at_str,
            )

        try:
            merged_dt = parse_time(merged_at_str) if merged_at_str else None
        except ValueError:
            merged_dt = None

        found_watch_release = find_pr_in_stable_releases(
            _load_stable_releases(),
            config.github_repository,
            pr_number,
            merged_dt,
            merge_commit_sha=merge_sha,
            store=store,
            compare_fetcher=fetch_cmp,
            now_iso=now_iso,
        )
        if found_watch_release is None:
            continue

        tag, rel_url = found_watch_release
        note = f"#{pr_number} shipped in {tag} ({rel_url})."
        try:
            post(thread_id, note)
            store.mark_release_watch_notified(
                config.github_repository,
                pr_number,
                thread_id,
                notified_tag=tag,
                notified_at=now_iso,
            )
            notified_in_tick.add((pr_number, thread_id))
            summary["watch_release_updates"] += 1
            summary["release_updates"] += 1
        except Exception as error:
            logging.warning("Could not post release watch update for #%s to %s: %s", pr_number, thread_id, error)

    return summary


__all__ = [
    "AGENT_NAME",
    "PROMPT",
    "TOOLS",
    "AgentResult",
    "build_prompt",
    "handle_routed_message",
    "handle_thread_followup",
    "poll_review_thread_commits",
    "poll_review_thread_lifecycle",
    "recheck_pr_issues",
    "run_review",
    "sync_board",
]
