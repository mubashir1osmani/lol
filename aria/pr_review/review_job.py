"""Discord thread lifecycle for a LiteLLM pull-request pre-review.

Posts only in Discord. GitHub is read through review_github; the model call
goes through review_llm. A per-PR cooldown and an in-process lock limit
repeat work.
"""

import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta

from aria.core.ack import acknowledge_message
from aria.core.routing import explicit_review
from aria.pr_review.triggers import apply_triggers
from aria.core.api import (
    TransientAPIError,
    edit_original_interaction,
    fetch_channel,
    fetch_channel_messages,
    fetch_latest_message_id,
    fetch_message,
    fetch_pull_request,
    fetch_recent_messages,
    post_message,
    start_public_thread,
)
from aria.core.config import Config, is_discord_id
from aria.engagement.poller import extract_pr_numbers_ordered
from aria.pr_review.release_watch import (
    extract_watch_pr_numbers,
    handle_release_watch_request,
    is_release_watch_request,
    is_release_watch_text,
)
from aria.pr_review.review_agent import history_text, redact, run_review_session
from aria.pr_review.review_llm import complete_litellm
from aria.pr_review.review_planner import (
    MAX_PRS_PER_PLAN,
    PRReviewOutcome,
    ReviewPlan,
    compose_consolidated_review,
    plan_review_request,
    should_override_maintainer_request_to_review,
)
from aria.pr_review.reviews import (
    MAX_PRS_PER_MESSAGE,
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    asks_for_review,
    classify_review_request,
    cooldown_remaining,
    discord_safe,
    mentions_bot_in_text,
    normalize_raised_issues,
    normalize_verdict,
    parse_raised_issues,
    recheck_number,
    replies_to_bot,
    should_review_message,
    thread_message_skip_reason,
    wants_recheck,
)
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store

_DISCORD_EPOCH_MS = 1420070400000
_RECOVERY_LOOKBACK_HOURS = 24
_RECOVERY_MAX_ATTEMPTS = 3


def _review_verdict_log_label(verdict: str | None, *, ready: bool) -> str:
    """Short log label reflecting the actual review verdict rather than gate readiness."""
    raw = str(verdict or "").strip().lower()
    if raw == "incomplete":
        return "incomplete"
    norm = normalize_verdict(raw)
    if norm == VERDICT_LOOKS_GOOD:
        return "looks-good"
    if norm == VERDICT_NEEDS_WORK:
        return "needs-work"
    if norm == VERDICT_BELOW_STANDARDS:
        return "below-standards"
    return "looks-good" if ready else "needs-work"

_inflight: set[tuple[str, int]] = set()
_inflight_guard = threading.Lock()
_posted_plan_keys: set[tuple[str, str, str]] = set()
_message_locks: dict[tuple[str, str], threading.Lock] = {}
_message_locks_guard = threading.Lock()


def _store_dedupe_scope(store: Store | None) -> str:
    path = str(getattr(store, "path", "") or "")
    if not path or path == ":memory:":
        return f"mem:{id(store)}"
    return path


def _claim_plan_post_key(store: Store | None, channel_id: str, message_id: str) -> bool:
    """In-process dedupe so the same Discord request message is never posted twice."""
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        return True
    key = (_store_dedupe_scope(store), str(channel_id), str(message_id))
    with _inflight_guard:
        if key in _posted_plan_keys:
            return False
        if len(_posted_plan_keys) > 2000:
            _posted_plan_keys.clear()
        _posted_plan_keys.add(key)
        return True


def _unclaim_plan_post_key(store: Store | None, channel_id: str, message_id: str) -> None:
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        return
    with _inflight_guard:
        _posted_plan_keys.discard((_store_dedupe_scope(store), str(channel_id), str(message_id)))


def reset_plan_dedupe_for_tests() -> None:
    with _inflight_guard:
        _posted_plan_keys.clear()


class ReviewError(RuntimeError):
    """A failure safe to show in Discord. The message is written by this bot."""


def _message_lock(channel_id: str, message_id: str) -> threading.Lock:
    key = (str(channel_id), str(message_id))
    with _message_locks_guard:
        if len(_message_locks) > 1000:
            _message_locks.clear()
        lock = _message_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _message_locks[key] = lock
        return lock


def _spawn(target) -> threading.Thread:
    import contextvars
    from aria.core.tracing import capture_otel_context, ensure_otel_context, flush_tracing

    ctx = contextvars.copy_context()
    otel_ctx = capture_otel_context()

    def _runner() -> None:
        try:
            def _run_with_otel() -> None:
                with ensure_otel_context(otel_ctx, force=True):
                    target()

            ctx.run(_run_with_otel)
        except Exception:
            logging.exception("Review worker failed")
        finally:
            flush_tracing()

    thread = threading.Thread(target=_runner, name="pr-review", daemon=True)
    thread.start()
    return thread


def _spawn_review(number: int, fn, *, detached: bool = False) -> threading.Thread:
    from aria.core.tracing import detached_trace_context

    def _task() -> None:
        try:
            if detached:
                with detached_trace_context():
                    fn()
            else:
                fn()
        except Exception:
            logging.exception("PR review worker crashed for #%s", number)

    return _spawn(_task)


def _try_lock(repository: str, number: int) -> bool:
    key = (repository.lower(), number)
    with _inflight_guard:
        if key in _inflight:
            return False
        _inflight.add(key)
        return True


def _unlock(repository: str, number: int) -> None:
    with _inflight_guard:
        _inflight.discard((repository.lower(), number))


def _post(channel_id: str, token: str, content: str, *, user_id: str | None = None, role_id: str | None = None) -> dict | None:
    from aria.core import api as _api
    from aria.pr_review import review_agent as _review_agent

    users = [user_id] if user_id else []
    poster = post_message
    if poster is _api.post_message and getattr(_review_agent, "post_message", None) is not _api.post_message:
        poster = _review_agent.post_message
    return poster(
        channel_id,
        token,
        {"content": content, "allowed_mentions": {"parse": [], "users": users}},
        mention_roles=[role_id] if role_id else None,
    )


def _ensure_thread(
    config: Config,
    store: Store,
    number: int,
    channel_id: str,
    message_id: str,
    *,
    thread_name: str | None = None,
) -> str:
    repository = config.github_repository
    record = store.review_thread(repository, number)
    if record:
        return record["thread_id"]
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        raise ReviewError("couldn't tell which message to thread.")
    with _message_lock(channel_id, message_id):
        record = store.review_thread(repository, number)
        if record:
            return record["thread_id"]
        existing_on_message = store.review_thread_by_message(channel_id, message_id)
        if existing_on_message:
            thread_id = existing_on_message["thread_id"]
        else:
            name = (thread_name or f"PR #{number}")[:100]
            try:
                thread = start_public_thread(channel_id, message_id, config.discord_token, name)
            except RuntimeError as error:
                if "HTTP 403" in str(error):
                    logging.error(
                        "Could not open a review thread in channel %s: %s. "
                        "The bot needs Create Public Threads and Send Messages in Threads.",
                        channel_id, error,
                    )
                    raise ReviewError(
                        "couldn't open a thread. the bot needs create public threads and send messages in threads."
                    ) from error
                logging.error("Could not open a review thread for #%s: %s", number, error)
                raise ReviewError("couldn't open a thread on that message.") from error
            thread_id = thread["id"]
        now = iso(datetime.now(UTC))
        store.save_review_thread(
            repository=repository,
            number=number,
            channel_id=channel_id,
            message_id=message_id,
            thread_id=thread_id,
            created_at=now,
        )
        return thread_id


def _record_request_outcome(
    store: Store,
    repository: str,
    number: int,
    message_id: str | None,
    *,
    status: str,
    error: str = "",
    increment_attempts: bool = False,
) -> None:
    if not message_id or not is_discord_id(message_id):
        return
    try:
        store.mark_review_request(
            repository,
            number,
            message_id,
            status,
            error=error,
            updated_at=iso(datetime.now(UTC)),
            increment_attempts=increment_attempts,
        )
    except Exception:
        logging.warning("Could not update review_requests status for #%s (msg %s)", number, message_id)


def _capture_posted_review_trace_if_configured(
    config: Config,
    store: Store,
    *,
    pr_number: int,
    posted_body: str,
    verdict: str = "",
    title: str = "",
    head_sha: str = "",
    files: list | tuple | None = None,
    model_used: str = "",
    posted_message_id: str = "",
) -> None:
    """Capture a finished posted PR review trace into the Lens training dataset ``aria-train`` (fail-open)."""
    if getattr(config, "review_dry_run", False):
        return
    try:
        from aria.pr_review.review_feedback import capture_posted_review_trace

        capture_posted_review_trace(
            store,
            pr_number=pr_number,
            repository=config.github_repository,
            posted_body=posted_body,
            verdict=verdict,
            title=title,
            head_sha=head_sha,
            files=files,
            model_used=model_used,
            posted_message_id=posted_message_id,
        )
    except Exception:
        logging.warning("Posted review trace capture failed for #%s; review result preserved", pr_number, exc_info=True)


def _trigger_e2e_if_enabled(
    config: Config,
    store: Store,
    *,
    pr_number: int,
    thread_id: str,
    review_message_id: str,
    snapshot: object = None,
    files: list | tuple | None = None,
    verdict: str = "",
    existing_content: str | None = None,
) -> None:
    """Invoke post-review E2E decision + sandbox runner when E2E_SANDBOX_ENABLED is active."""
    if not getattr(config, "e2e_sandbox_enabled", False):
        return
    from aria.pr_review.e2e_sandbox import check_e2e_enabled, maybe_run_e2e_after_review
    from aria.pr_review.reviews import files_from_unified_diff

    active, _reason = check_e2e_enabled(config)
    if not active:
        return
    try:
        title = str(getattr(snapshot, "title", "") or "")
        body = str(getattr(snapshot, "body", "") or "")
        diff = str(getattr(snapshot, "diff", "") or "")
        draft = bool(getattr(snapshot, "draft", False))
        merged = bool(getattr(snapshot, "merged", False))
        state = str(getattr(snapshot, "state", "open") or "open")
        file_list = list(files or ())
        if not file_list and diff:
            file_list = [f.get("filename", "") for f in files_from_unified_diff(diff) if isinstance(f, dict)]
        maybe_run_e2e_after_review(
            config,
            store,
            pr_number=pr_number,
            thread_id=thread_id,
            review_message_id=review_message_id,
            title=title,
            body=body,
            diff=diff,
            files=file_list,
            draft=draft,
            merged=merged,
            state=state,
            verdict=verdict,
            existing_content=existing_content,
            background=True,
        )
    except Exception:
        logging.exception("Post-review E2E trigger failed for #%s; review result preserved", pr_number)


def perform_review(
    config: Config,
    store: Store,
    number: int,
    *,
    channel_id: str | None = None,
    message_id: str | None = None,
    source: str = "message",
    source_title: str | None = None,
    candidate_numbers: list[int] | None = None,
    post_to_discord: bool = True,
    specific_asks: tuple[str, ...] | list[str] = (),
    total_prs_in_plan: int = 1,
    thread_id_override: str | None = None,
) -> dict:
    """Run one pre-review. Returns a small status dict for the caller."""
    from contextlib import nullcontext
    from aria.pr_review.review_llm import active_cost_tracker, cost_tracking_scope
    from aria.core.tracing import (
        AGENT_PR_REVIEW,
        agent_span,
        current_agent_name,
        current_span,
        discord_source_url,
        log_decision,
        make_run_session_id,
        truncate_source_title,
    )

    repository = config.github_repository
    existing_rec = store.review_thread(repository, number) if current_agent_name() is None else None
    src_channel = channel_id or (existing_rec.get("thread_id") if existing_rec else None) or (existing_rec.get("channel_id") if existing_rec else None)
    src_message = message_id if channel_id else (None if (existing_rec and existing_rec.get("thread_id")) else (existing_rec.get("message_id") if existing_rec else None))
    resolved_title = truncate_source_title(source_title, fallback=f"PR #{number} review ({source})")
    tags = [f"pr:{int(number)}", f"source:{source}"]
    if src_channel:
        tags.append(f"channel:{src_channel}")
    outer_cm = (
        agent_span(
            AGENT_PR_REVIEW,
            session_id=make_run_session_id(f"{AGENT_PR_REVIEW}:{repository}#{number}"),
            input_value={
                "repository": repository,
                "pr_number": int(number),
                "channel_id": str(channel_id or ""),
                "message_id": str(message_id or ""),
                "source": source,
            },
            attributes={
                "pr.repository": repository,
                "pr.number": int(number),
                "review.source": source,
            },
            source_type="discord",
            source_url=discord_source_url(getattr(config, "discord_guild_id", None), src_channel, src_message),
            source_title=resolved_title,
            metadata={
                "repository": repository,
                "pr_numbers": [int(number)],
                "channel_id": str(src_channel or ""),
                "source": source,
            },
            tags=tags,
        )
        if current_agent_name() is None
        else nullcontext()
    )
    per_pr_budget = max(0.0, float(getattr(config, "review_max_cost_usd", 1.0)))
    outer_tracker = active_cost_tracker()
    needs_fresh_budget = outer_tracker is None or float(getattr(outer_tracker, "budget_usd", 0.0) or 0.0) <= 0.0
    cost_cm = (
        cost_tracking_scope(per_pr_budget, reuse_existing=False)
        if needs_fresh_budget
        else nullcontext(outer_tracker)
    )
    with outer_cm as outer_span:
        with cost_cm as cost_tracker:
            if not _try_lock(repository, number):
                log_decision(
                    "review_skipped",
                    "PR review for #%s skipped (%s); already in progress",
                    number,
                    source,
                    attributes={
                        "pr.number": int(number),
                        "review.source": source,
                        "review.skip_reason": "in_flight_dedupe",
                    },
                )
                outcome = {"status": "busy", "thread_id": None, "detail": "already checking that pr.", "skip_reason": "in_flight_dedupe"}
                target_span = outer_span if outer_span is not None else current_span()
                target_span.set_attributes({"review.status": "busy", "review.skip_reason": "in_flight_dedupe"})
                target_span.set_output(outcome)
                return outcome
            try:
                outcome = _perform_review(
                    config,
                    store,
                    number,
                    channel_id=channel_id,
                    message_id=message_id,
                    source=source,
                    candidate_numbers=candidate_numbers,
                    post_to_discord=post_to_discord,
                    specific_asks=specific_asks,
                    total_prs_in_plan=total_prs_in_plan,
                    thread_id_override=thread_id_override,
                )
                if outer_span is not None:
                    if cost_tracker is not None and cost_tracker.llm_calls > 0:
                        outer_span.set_attributes(cost_tracker.span_attributes())
                    outer_span.set_output(outcome)
                return outcome
            except Exception as error:
                logging.exception("Unexpected error during PR review for #%s (%s)", number, source)
                _record_request_outcome(
                    store, repository, number, message_id, status="failed", error=str(error), increment_attempts=True,
                )
                outcome = {
                    "status": "error",
                    "thread_id": None,
                    "detail": "the reviewer hit an error. try /recheck in a bit.",
                    "skip_reason": "unexpected_error",
                }
                target_span = outer_span if outer_span is not None else current_span()
                target_span.set_attributes({
                    "review.status": "error",
                    "review.skip_reason": "unexpected_error",
                    "review.error": str(error)[:240],
                })
                if outer_span is not None:
                    outer_span.set_output(outcome)
                return outcome
            finally:
                if needs_fresh_budget and outer_tracker is not None and cost_tracker is not outer_tracker:
                    outer_tracker.merge_from(cost_tracker)
                _unlock(repository, number)


def _perform_review(
    config,
    store,
    number,
    *,
    channel_id,
    message_id,
    source,
    candidate_numbers: list[int] | None = None,
    post_to_discord: bool = True,
    specific_asks: tuple[str, ...] | list[str] = (),
    total_prs_in_plan: int = 1,
    thread_id_override: str | None = None,
) -> dict:
    from aria.core.tracing import current_span, log_decision

    repository = config.github_repository
    record = store.review_thread(repository, number)
    request_message_id = message_id if is_discord_id(message_id) else (record["message_id"] if record else None)
    remaining = cooldown_remaining(record, config.review_cooldown_seconds, datetime.now(UTC))
    if remaining:
        minutes = max(1, (remaining + 59) // 60)
        detail = f"checked recently. try again in {minutes}m."
        if record:
            detail = f"checked recently. see <#{record['thread_id']}>. try again in {minutes}m."
        log_decision(
            "review_skipped",
            "PR review for #%s skipped (%s); cooldown %ss",
            number,
            source,
            remaining,
            attributes={
                "pr.number": int(number),
                "review.source": source,
                "review.skip_reason": "cooldown",
                "review.cooldown_remaining_seconds": int(remaining),
            },
        )
        current_span().set_attributes({
            "review.status": "cooldown",
            "review.skip_reason": "cooldown",
            "review.cooldown_remaining_seconds": int(remaining),
        })
        if record and record.get("last_reviewed_at"):
            _record_request_outcome(store, repository, number, request_message_id, status="done")
        cooldown_thread = (record["thread_id"] if record else None) or (
            str(thread_id_override) if thread_id_override and is_discord_id(thread_id_override) else None
        )
        if post_to_discord and source == "recheck" and cooldown_thread:
            try:
                _post(cooldown_thread, config.discord_token, detail)
            except Exception:
                logging.warning("Could not post the cooldown note for #%s", number)
        return {
            "status": "cooldown",
            "thread_id": cooldown_thread,
            "detail": detail,
            "skip_reason": "cooldown",
            "cooldown_seconds": int(remaining),
            "pr_number": int(number),
        }
    day = datetime.now(UTC).date().isoformat()
    if not store.claim_daily_run(day, config.review_daily_run_budget):
        detail = "ran out of budget for today. try again tomorrow."
        log_decision(
            "review_skipped",
            "PR review for #%s skipped (%s); daily run budget exhausted",
            number,
            source,
            attributes={
                "pr.number": int(number),
                "review.source": source,
                "review.skip_reason": "daily_budget",
            },
        )
        current_span().set_attributes({
            "review.status": "budget",
            "review.skip_reason": "daily_budget",
        })
        _record_request_outcome(
            store, repository, number, request_message_id, status="failed", error=detail, increment_attempts=True,
        )
        budget_thread = (record["thread_id"] if record else None) or (
            str(thread_id_override) if thread_id_override and is_discord_id(thread_id_override) else None
        )
        if post_to_discord and budget_thread:
            try:
                _post(budget_thread, config.discord_token, detail)
            except Exception:
                logging.exception("Could not post the daily budget note for #%s", number)
        return {
            "status": "budget",
            "thread_id": budget_thread,
            "detail": detail,
            "skip_reason": "daily_budget",
            "pr_number": int(number),
        }
    log_decision(
        "review_started",
        "Reviewing #%s (%s)",
        number,
        source,
        attributes={"pr.number": int(number), "review.source": source},
    )
    thread_channel = channel_id or (record["channel_id"] if record else None)
    thread_message = message_id or (record["message_id"] if record else None)
    if thread_id_override and is_discord_id(thread_id_override):
        thread_id = str(thread_id_override)
        if not record and is_discord_id(thread_channel) and is_discord_id(thread_message):
            store.save_review_thread(
                repository=repository,
                number=number,
                channel_id=str(thread_channel),
                message_id=str(thread_message),
                thread_id=thread_id,
                created_at=iso(datetime.now(UTC)),
            )
    else:
        try:
            thread_id = _ensure_thread(config, store, number, thread_channel or "", thread_message or "")
        except ReviewError as error:
            skip_reason = "thread_resolution_failed"
            log_decision(
                "review_skipped",
                "PR review for #%s skipped (%s); could not resolve thread: %s",
                number,
                source,
                error,
                attributes={
                    "pr.number": int(number),
                    "review.source": source,
                    "review.skip_reason": skip_reason,
                    "review.error": str(error)[:240],
                },
            )
            current_span().set_attributes({
                "pr.number": int(number),
                "review.status": "error",
                "review.skip_reason": skip_reason,
                "review.error": str(error)[:240],
            })
            _record_request_outcome(
                store, repository, number, request_message_id, status="failed", error=str(error), increment_attempts=True,
            )
            return {
                "status": "error",
                "thread_id": None,
                "detail": str(error),
                "skip_reason": skip_reason,
                "pr_number": int(number),
            }
    if source == "recovery":
        healed = reconcile_review_from_discord(
            config,
            store,
            number,
            channel_id=thread_channel or "",
            message_id=thread_message or "",
            thread_id=thread_id,
            candidate_numbers=candidate_numbers,
        )
        if healed is not None:
            log_decision(
                "review_skipped",
                "PR review for #%s skipped (%s); already reviewed in discord history",
                number,
                source,
                attributes={
                    "pr.number": int(number),
                    "discord.thread_id": str(thread_id),
                    "review.source": source,
                    "review.skip_reason": "channel_self_heal",
                },
            )
            current_span().set_attributes({
                "pr.number": int(number),
                "discord.thread_id": str(thread_id),
                "review.status": "already_reviewed",
                "review.skip_reason": "channel_self_heal",
            })
            return {
                "status": "already_reviewed",
                "pr_number": int(number),
                "thread_id": thread_id,
                "skip_reason": "channel_self_heal",
                "detail": "already reviewed in discord history.",
            }
    try:
        history = ""
        try:
            history = history_text(fetch_recent_messages(thread_id, config.discord_token, limit=15))
        except Exception:
            logging.warning("Could not read thread history for #%s", number)
        if source != "watch" and (config.github_actor_token or config.review_dry_run):
            apply_triggers(config, store, number, lambda text: _post(thread_id, config.discord_token, text))
        import inspect

        session_kwargs: dict = {"mode": "review", "history": history}
        target_fn = getattr(run_review_session, "side_effect", None)
        inspect_target = target_fn if callable(target_fn) else run_review_session
        try:
            params = inspect.signature(inspect_target).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if not post_to_discord and (accepts_var_kw or "post_to_discord" in params):
            session_kwargs["post_to_discord"] = False
        if specific_asks and (accepts_var_kw or "specific_asks" in params):
            session_kwargs["specific_asks"] = tuple(specific_asks)
        if int(total_prs_in_plan or 1) > 1 and (accepts_var_kw or "total_prs_in_plan" in params):
            session_kwargs["total_prs_in_plan"] = int(total_prs_in_plan)
        result = run_review_session(config, store, number, thread_id, **session_kwargs)
    except Exception as error:
        logging.exception("Review agent failed for #%s", number)
        current_span().set_attributes({
            "pr.number": int(number),
            "discord.thread_id": str(thread_id),
            "review.status": "error",
            "review.skip_reason": "review_session_error",
            "review.error": str(error)[:240],
        })
        _record_request_outcome(
            store, repository, number, request_message_id, status="failed", error=str(error), increment_attempts=True,
        )
        return {
            "status": "error",
            "thread_id": thread_id,
            "detail": "the reviewer hit an error. try /recheck in a bit.",
            "skip_reason": "review_session_error",
            "pr_number": int(number),
        }
    posted_ids = list(getattr(result, "posted_message_ids", ()) or ())
    primary_msg_id = posted_ids[0] if posted_ids else ""
    findings = list(getattr(result, "findings", ()) or ())
    bullets = list(getattr(result, "bullets", ()) or ())
    reply_dict = getattr(result, "reply", None)
    has_code_findings = bool(
        findings or (isinstance(reply_dict, dict) and bool(reply_dict.get("findings")))
    )
    # A model/provider failure or incomplete empty review is not a finished review:
    # never ship looks good when review_incomplete, and don't start the cooldown or mark done.
    model_failed = bool(result.exhausted == "error" and not result.verdict_posted)
    review_is_incomplete = bool(
        getattr(result, "incomplete", False)
        or (isinstance(reply_dict, dict) and bool(reply_dict.get("review_incomplete")))
        or str(getattr(result, "verdict", "") or "").strip().lower() == "incomplete"
    )
    if review_is_incomplete and str(getattr(result, "verdict", "") or "").strip().lower() == "looks good":
        result.verdict = "incomplete"
        result.ready = False
        if isinstance(reply_dict, dict):
            reply_dict["verdict"] = "incomplete"
            reply_dict["code_verdict"] = "incomplete"
    incomplete_empty = bool(
        (not result.verdict_posted and result.exhausted == "incomplete")
        or (review_is_incomplete and not has_code_findings)
    )
    if post_to_discord and model_failed:
        _record_request_outcome(
            store, repository, number, request_message_id,
            status="failed", error=str(result.text or "model call failed"), increment_attempts=True,
        )
    elif post_to_discord and incomplete_empty:
        _record_request_outcome(
            store, repository, number, request_message_id,
            status="incomplete", error="review incomplete: no code-grounded findings", increment_attempts=True,
        )
    elif post_to_discord:
        verdict = str(getattr(result, "verdict", "") or "")
        raised_issues = (
            []
            if getattr(result, "ready", False)
            else normalize_raised_issues(findings=findings, bullets=bullets)
        )
        store.mark_review_done(
            repository,
            number,
            iso(datetime.now(UTC)),
            result.head_sha or "",
            raised_issues=raised_issues,
            verdict=verdict or None,
        )
        _record_request_outcome(store, repository, number, request_message_id, status="done", increment_attempts=True)
        if result.verdict_posted and primary_msg_id:
            _capture_posted_review_trace_if_configured(
                config,
                store,
                pr_number=number,
                posted_body=getattr(result, "posted_body", "") or "",
                verdict=verdict,
                title=getattr(result, "pr_title", "") or "",
                head_sha=getattr(result, "head_sha", "") or "",
                files=getattr(result, "files", None),
                model_used=getattr(result, "model_used", "") or "",
                posted_message_id=primary_msg_id,
            )
            _trigger_e2e_if_enabled(
                config,
                store,
                pr_number=number,
                thread_id=thread_id,
                review_message_id=primary_msg_id,
                snapshot=getattr(result, "snapshot", None),
                files=getattr(result, "files", None),
                verdict=verdict,
                existing_content=getattr(result, "posted_body", None) or None,
            )
    if result.verdict_posted:
        verdict_label = _review_verdict_log_label(result.verdict, ready=bool(result.ready))
        log_decision(
            "review_verdict_posted" if post_to_discord else "review_verdict_collected",
            "%s a %s review for #%s in thread %s",
            "Posted" if post_to_discord else "Collected",
            verdict_label,
            number,
            thread_id,
            attributes={
                "pr.number": int(number),
                "discord.thread_id": str(thread_id),
                "review.verdict": result.verdict or ("ready" if result.ready else "needs_changes"),
                "review.ready": bool(result.ready),
                "review.findings_count": len(findings),
                "review.posted_message_id": primary_msg_id,
                "review.posted_message_ids": posted_ids,
            },
        )
    elif result.exhausted:
        log_decision(
            "review_exhausted",
            "Review for #%s ran out of budget (%s)",
            number,
            result.exhausted,
            attributes={
                "pr.number": int(number),
                "discord.thread_id": str(thread_id),
                "review.exhausted": str(result.exhausted),
            },
        )
    if model_failed:
        status_label = "error"
    elif incomplete_empty:
        status_label = "incomplete"
    else:
        status_label = "posted" if post_to_discord else ("reviewed" if result.verdict_posted else "error")
    span_attrs: dict[str, object] = {
        "pr.number": int(number),
        "discord.thread_id": str(thread_id),
        "review.status": status_label,
        "review.verdict": result.verdict or "",
        "review.verdict_posted": bool(result.verdict_posted),
        "review.findings_count": len(findings),
        "review.code_findings": has_code_findings,
    }
    if post_to_discord:
        span_attrs["review.findings"] = findings[:10]
        span_attrs["review.posted_message_id"] = primary_msg_id
        span_attrs["review.posted_message_ids"] = posted_ids
    else:
        span_attrs["review.post_deferred_to_plan"] = True
    current_span().set_attributes(span_attrs)
    return {
        "status": status_label,
        "pr_number": int(number),
        "thread_id": thread_id,
        "verdict": result.verdict,
        "verdict_posted": bool(result.verdict_posted),
        "ready": result.ready,
        "findings_count": len(findings),
        "findings": findings[:10],
        "bullets": bullets[:10],
        "head_sha": getattr(result, "head_sha", "") or "",
        "author_id": getattr(result, "author_id", None),
        "pr_title": getattr(result, "pr_title", "") or "",
        "model_used": getattr(result, "model_used", "") or "",
        "fallback_used": bool(getattr(result, "fallback_used", False)),
        "escalated": bool(getattr(result, "escalated", False)),
        "exhausted": getattr(result, "exhausted", None),
        "posted_message_id": primary_msg_id,
        "posted_message_ids": posted_ids,
        "posted_body": getattr(result, "posted_body", "") or "",
        "reply": getattr(result, "reply", None),
        "snapshot": getattr(result, "snapshot", None),
        "files": list(getattr(result, "files", ()) or ()),
        "trace_id": str(getattr(result, "trace_id", "") or ""),
        "session_id": str(getattr(result, "session_id", "") or ""),
        "head_files": dict(getattr(result, "head_files", {}) or {}),
        "detail": result.text,
    }


def _ephemeral(content: str) -> dict:
    return {"type": 4, "data": {"content": content, "flags": 64, "allowed_mentions": {"parse": []}}}


def _defer(*, ephemeral: bool = False) -> dict:
    data: dict = {}
    if ephemeral:
        data["flags"] = 64
    return {"type": 5, "data": data}


def _option(payload: dict, name: str) -> str:
    for option in (payload.get("data") or {}).get("options") or []:
        if isinstance(option, dict) and option.get("name") == name and isinstance(option.get("value"), str):
            return option["value"]
    return ""


def handle_review_command(config: Config, store: Store, payload: dict) -> dict:
    name = (payload.get("data") or {}).get("name")
    if name == "recheck":
        return _recheck_command(config, store, payload)
    if name == "review-pr":
        return _review_command(config, store, payload)
    return _ephemeral("unknown command.")


def _review_command(config: Config, store: Store, payload: dict) -> dict:
    channel = payload.get("channel") or {}
    if isinstance(channel, dict) and channel.get("type") in {10, 11, 12}:
        return _ephemeral("run /review-pr in the channel. inside a review thread, use /recheck.")
    channel_id = payload.get("channel_id")
    if not channel_id or (not config.review_watch_all_channels and channel_id not in config.review_channel_ids):
        return _ephemeral("run /review-pr in a channel this bot watches for reviews.")
    numbers = should_review_message(
        {"content": _option(payload, "url"), "author": {"bot": False}},
        config.github_repository,
        require_ask=False,
    )
    if not numbers:
        return _ephemeral("that isn't a berriai/litellm pull request url.")
    _ack(config, channel_id, _source_message_id(payload), payload)
    number = numbers[0]
    record = store.review_thread(config.github_repository, number)
    if record:
        remaining = cooldown_remaining(record, config.review_cooldown_seconds, datetime.now(UTC))
        if remaining:
            minutes = max(1, (remaining + 59) // 60)
            return _ephemeral(f"checked recently. see <#{record['thread_id']}>. try again in {minutes}m.")
        _spawn_review(number, lambda: perform_review(config, store, number, source="recheck"), detached=True)
        extra = ""
        if len(numbers) > 1:
            extra = " i only take one url per command."
        return _ephemeral(f"updating the review in <#{record['thread_id']}>.{extra}")
    token = payload.get("token") if isinstance(payload.get("token"), str) else ""
    application_id = str(payload.get("application_id") or "")
    _spawn_review(number, lambda: _finish_new_command(config, store, number, channel_id, application_id, token), detached=True)
    return _defer(ephemeral=False)


def _finish_new_command(config, store, number, channel_id, application_id, token) -> None:
    def edit(content: str) -> dict | None:
        if not token:
            return None
        try:
            return edit_original_interaction(application_id, token, {
                "content": content,
                "allowed_mentions": {"parse": []},
            })
        except Exception:
            logging.exception("Could not update the /review-pr reply for #%s", number)
            return None

    try:
        ack = edit(f"checking #{number}. i'll put the review in a thread.")
        message_id = ack.get("id") if isinstance(ack, dict) else None
        result = perform_review(
            config, store, number,
            channel_id=channel_id,
            message_id=message_id if is_discord_id(message_id) else None,
            source="new",
        )
    except Exception:
        logging.exception("PR review command failed for #%s", number)
        edit("couldn't review that pr. try again in a minute.")
        return
    thread_id = result.get("thread_id")
    if result.get("status") == "posted" and thread_id:
        edit(f"review for #{number} is in <#{thread_id}>.")
        return
    edit(result.get("detail") or "couldn't review that pr. try again in a minute.")


def review_record_for_command(config: Config, store: Store, payload: dict) -> dict | None:
    """The review thread a slash command was used in.

    The channel id is the thread. A parent channel id is not a thread id, and
    the parent does not have to be listed in REVIEW_CHANNEL_IDS.
    """
    channel = payload.get("channel") if isinstance(payload.get("channel"), dict) else {}
    channel_id = payload.get("channel_id")
    nested_id = channel.get("id")
    if channel.get("type") in {10, 11, 12} and is_discord_id(nested_id):
        channel_id = nested_id
    if not is_discord_id(channel_id):
        logging.warning(
            "/recheck did not include a thread id (channel_id=%s parent_id=%s type=%s)",
            channel_id, channel.get("parent_id"), channel.get("type"),
        )
        return None
    record = store.review_thread_by_discord(str(channel_id))
    if not record or record["repository"].lower() != config.github_repository.lower():
        logging.warning(
            "/recheck channel %s is not a review thread (parent_id=%s type=%s)",
            channel_id, channel.get("parent_id"), channel.get("type"),
        )
        return None
    return record


def recheck_followup_text(result: dict) -> str:
    """Text for the slash-command follow-up. Cooldown and budget are shown, not only logged."""
    status = result.get("status")
    detail = result.get("detail") if isinstance(result.get("detail"), str) else ""
    thread_id = result.get("thread_id")
    if status == "posted" and thread_id:
        return f"updated the review in <#{thread_id}>."
    if status == "budget":
        return detail or "ran out of budget for today. try again tomorrow."
    if status == "cooldown":
        return detail or "checked recently. try again in a bit."
    if status == "busy":
        return detail or "already checking that pr."
    return detail or "couldn't recheck. try again in a bit."


def _ack(config: Config, channel_id: object, message_id: object, source: dict | None = None) -> None:
    if not isinstance(source, dict):
        acknowledge_message(config, channel_id, message_id)
        return
    guild = source.get("_guild")
    guild_id = source.get("guild_id")
    loop = source.get("_loop")
    if guild is None and not guild_id and loop is None:
        acknowledge_message(config, channel_id, message_id)
        return
    acknowledge_message(config, channel_id, message_id, guild=guild, guild_id=guild_id, loop=loop)


def _source_message_id(payload: dict) -> str | None:
    """A slash command can name a message. Most do not, and then there is nothing to react to."""
    message = payload.get("message")
    if isinstance(message, dict) and is_discord_id(message.get("id")):
        return str(message["id"])
    return None


def _recheck_record_from_conversation(config: Config, store: Store, payload: dict) -> tuple[dict | None, str]:
    """/recheck in a thread Aria doesn't track yet: find the PR in the conversation and adopt the thread."""
    channel = payload.get("channel") if isinstance(payload.get("channel"), dict) else {}
    thread_id = str(channel.get("id") or payload.get("channel_id") or "")
    if channel.get("type") not in {10, 11, 12} or not is_discord_id(thread_id):
        return None, "run /recheck inside a pr review thread, or drop the berriai/litellm pull url."
    user = (payload.get("member") or {}).get("user") or payload.get("user") or {}
    pseudo = {
        "id": "",
        "channel_id": thread_id,
        "parent_id": str(channel.get("parent_id") or ""),
        "is_thread": True,
        "author": {"id": str(user.get("id") or ""), "bot": False},
        "content": "recheck",
    }
    records = resolve_thread_review_records(config, store, pseudo)
    if records:
        return records[0], ""
    lookup = pseudo.get("_pr_lookup")
    if getattr(lookup, "ambiguous", False):
        from aria.pr_review.pr_lookup import ambiguous_reply

        return None, ambiguous_reply(lookup.candidate_numbers)
    return None, _ASK_FOR_PR_LINK_TEXT


def _recheck_command(config: Config, store: Store, payload: dict) -> dict:
    record = review_record_for_command(config, store, payload)
    if not record:
        record, detail = _recheck_record_from_conversation(config, store, payload)
        if not record:
            logging.info("/recheck in %s: %s", payload.get("channel_id"), detail)
            return _ephemeral(detail)
    _ack(config, payload.get("channel_id"), _source_message_id(payload), payload)
    remaining = cooldown_remaining(record, config.review_cooldown_seconds, datetime.now(UTC))
    if remaining:
        minutes = max(1, (remaining + 59) // 60)
        detail = f"checked recently. try again in {minutes}m."
        _post_note(record["thread_id"], config.discord_token, detail, record.get("number"), "cooldown")
        return _ephemeral(detail)
    number = int(record["number"])
    token = payload.get("token") if isinstance(payload.get("token"), str) else ""
    application_id = str(payload.get("application_id") or "")
    # Defer first (type 5). The agent run follows up by editing this response,
    # so Discord gets an ack inside 3 seconds and the user sees the outcome.
    _spawn_review(number, lambda: _finish_recheck(config, store, number, application_id, token), detached=True)
    return _defer(ephemeral=True)


def _post_note(thread_id: str, token: str, detail: str, number, kind: str) -> None:
    try:
        _post(thread_id, token, detail)
    except Exception:
        logging.exception("Could not post the /recheck %s note for #%s", kind, number)


def _finish_recheck(config, store, number: int, application_id: str, token: str) -> None:
    try:
        result = perform_review(config, store, number, source="recheck")
        detail = recheck_followup_text(result)
    except Exception:
        logging.exception("Recheck failed for #%s", number)
        detail = "couldn't recheck. try again in a bit."
    _edit_recheck_followup(application_id, token, detail, number)


def _edit_recheck_followup(application_id: str, token: str, detail: str, number: int) -> None:
    if not token:
        logging.error("No interaction token for the /recheck follow-up on #%s", number)
        return
    delay = 0.3
    for attempt in range(4):
        try:
            edit_original_interaction(application_id, token, {
                "content": detail,
                "allowed_mentions": {"parse": []},
            })
            return
        except RuntimeError as error:
            if "HTTP 404" not in str(error) or attempt == 3:
                logging.exception("Could not send the /recheck follow-up for #%s", number)
                return
            # The deferred ack may not be stored yet. Retry so the note is shown.
            time.sleep(delay)
            delay *= 2
        except Exception:
            logging.exception("Could not send the /recheck follow-up for #%s", number)
            return


def schedule_webhook_recheck(config: Config, store: Store, event: str, payload: dict) -> None:
    """Re-check a pull request we already have a thread for. No-op unless enabled."""
    if not config.pr_review_enabled or not config.review_webhook_recheck:
        return
    number = recheck_number(event, payload)
    if number is None:
        return
    repository = payload.get("repository") if isinstance(payload.get("repository"), dict) else {}
    full_name = repository.get("full_name") if isinstance(repository, dict) else None
    if not isinstance(full_name, str) or full_name.lower() != config.github_repository.lower():
        return
    record = store.review_thread(config.github_repository, number)
    if not record:
        return
    _spawn_review(number, lambda: perform_review(config, store, number, source="webhook"), detached=True)


def _classify_complete(config: Config, system: str, text: str, *, session_id: str | None = None) -> str:
    from aria.core.tracing import AGENT_PR_REVIEW, build_trace_metadata
    model = config.review_classifier_model or config.review_model
    return complete_litellm(
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        metadata=build_trace_metadata(AGENT_PR_REVIEW, session_id=session_id),
    )


def message_decision(config: Config, message: dict, *, emit_agent_span: bool = True) -> tuple[bool, list[int]]:
    """Whether this message wants a review, and which LiteLLM PR numbers it names."""
    if not config.review_classify:
        numbers = should_review_message(
            message,
            config.github_repository,
            require_ask=config.review_require_ask,
            allow_shorthand=True,
        )
        return bool(numbers), numbers
    from contextlib import nullcontext
    from aria.core.tracing import (
        AGENT_PR_REVIEW,
        OPENINFERENCE_SPAN_KIND_CHAIN,
        agent_span,
        child_span,
        current_agent_name,
        current_session_id,
        discord_source_url,
        make_run_session_id,
        truncate_source_title,
    )

    text = message.get("content") or ""
    channel_id = message.get("channel_id") or message.get("id") or ""
    guild_id = str(message.get("guild_id") or getattr(config, "discord_guild_id", None) or "")
    msg_id = str(message.get("id") or "")
    author_id = str((message.get("author") or {}).get("id") or "")
    # Goal 2: per-run unique session id for standalone classifier invocations;
    # inherit the active run's session id when already inside an agent_span.
    active_sid = current_session_id()
    if active_sid:
        session_id = active_sid
    elif channel_id:
        session_id = make_run_session_id(f"{AGENT_PR_REVIEW}:classifier:{channel_id}")
    else:
        session_id = make_run_session_id(f"{AGENT_PR_REVIEW}:classifier")
    tags = ["step:classifier"]
    if channel_id:
        tags.append(f"channel:{channel_id}")
    outer_cm = (
        agent_span(
            AGENT_PR_REVIEW,
            session_id=session_id,
            input_value=text[:800],
            attributes={"discord.channel_id": str(channel_id), "discord.message_id": msg_id},
            source_type="discord",
            source_url=discord_source_url(guild_id, message.get("channel_id"), msg_id),
            source_title=truncate_source_title(text, fallback="PR review request"),
            user_id=author_id or None,
            metadata={"channel_id": str(channel_id), "message_id": msg_id, "repository": config.github_repository},
            tags=tags,
        )
        if emit_agent_span and current_agent_name() is None
        else nullcontext()
    )
    with outer_cm as outer_span:
        with child_span(
            "pr_review_classifier",
            kind=OPENINFERENCE_SPAN_KIND_CHAIN,
            input_value=text[:800],
            attributes={"discord.channel_id": str(channel_id)},
        ) as span:
            asked = classify_review_request(
                text,
                config.github_repository,
                complete=lambda system, body: _classify_complete(config, system, body, session_id=session_id),
            )
            numbers = (
                should_review_message(
                    message,
                    config.github_repository,
                    require_ask=False,
                    allow_shorthand=True,
                )
                if asked
                else []
            )
            out = {"asked": asked, "numbers": numbers}
            span.set_output(out)
            if outer_span is not None:
                outer_span.set_output(out)
            return asked, numbers


def _mentioned_numbers_in_thread(text: str, repository: str, records: list[dict]) -> list[dict]:
    known = {int(rec["number"]): rec for rec in records}
    mentioned: list[int] = []
    for num in extract_pr_numbers_ordered({"content": text}, repository, allow_hash=True, allow_shorthand=True):
        if num in known and num not in mentioned:
            mentioned.append(num)
    return [known[num] for num in mentioned]


_ARIA_MENTION_RE = re.compile(r"(?i)(?:^|[\s,(:])@aria\b")
_DISCORD_USER_MENTION_RE = re.compile(r"<@!?([1-9][0-9]{0,19})>")


def _mentions_bot(config: Config, message: dict) -> bool:
    """True when a Discord message explicitly @mentions Aria / this bot."""
    text = str(message.get("content") or "")
    bot_ids: set[str] = set()
    for candidate in (message.get("bot_user_id"), config.discord_application_id):
        if is_discord_id(candidate):
            bot_ids.add(str(candidate))
    if bot_ids:
        for match in _DISCORD_USER_MENTION_RE.finditer(text):
            if match.group(1) in bot_ids:
                return True
    mentions = message.get("mentions")
    if isinstance(mentions, list):
        for entry in mentions:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "")
            if mid and mid in bot_ids:
                return True
            if entry.get("bot"):
                uname = str(entry.get("username") or entry.get("global_name") or "").lower()
                if "aria" in uname or not bot_ids:
                    return True
    return _ARIA_MENTION_RE.search(text) is not None


_DISCORD_MENTION_TOKEN_RE = re.compile(r"<@[!&]?[0-9]+>")
_REVIEW_SHA_RE = re.compile(r"(?i)\b(?:sha|commit)\s*[:=#]?\s*([0-9a-f]{7,40})\b")


def _is_pure_tag_message(content: str) -> bool:
    """True when a bot message contains only Discord user/role mentions."""
    stripped = _DISCORD_MENTION_TOKEN_RE.sub("", content or "").strip()
    return not stripped


_LEADING_MENTION_PREFIX_RE = re.compile(r"^(?:<@[!&]?[0-9]+>\s*)+")
_PR_HEADER_ONLY_RE = re.compile(r"(?i)^\s*\*{0,2}\s*(?:PR\s*)?#\d+\s*\*{0,2}\s*:?\s*$")
_PR_LINE_PREFIX_RE = re.compile(r"(?i)^\s*(?:[-*•]\s*)?\*{0,2}\s*(?:PR\s*)?#\d+\s*\*{0,2}\s*[:\-–—]\s*")
_NON_REVIEW_BOT_RE = re.compile(
    r"(?i)(?:"
    r"\bwhich\s+pr\s+should\s+i\s+(?:review|look\s+at)\b"
    r"|\breply\s+with\s+the\s+number\s+or\s+the\s+pull\s+url\b"
    r"|\bdrop\s+the\s+\S+\s+pull\s+url\b"
    r"|\bflagging\s+a\s+maintainer\s+to\b"
    r"|\b(?:is|are)\s+already\s+merged,\s*so\s+(?:it\s+doesn['’]t|they\s+don['’]t)\s+need\s+maintainer\s+action\b"
    r"|\bis\s+currently\s+closed,\s*so\s+please\s+reopen\s+it\b"
    r")"
)
_NON_REVIEW_STATUS_LINE_RE = re.compile(
    r"(?i)(?:"
    r"^(?:checked\s+recently|ran\s+out\s+of\s+budget|already\s+checking|already\s+reviewed\s+in\s+this\s+thread|"
    r"couldn['’]t\s+|i\s+couldn['’]t\s+finish\s+this\s+review|the\s+reviewer\s+hit\s+an\s+error|"
    r"not\s+commenting\s+again\s+yet|daily\s+review\s+budget\s+exhausted|run\s+/recheck\s+inside)"
    r"|\b(?:was|were)\s+(?:all\s+)?checked\s+recently\b"
    r"|\bchecked\s+recently\b[^.\n]{0,40}\btry\s+again\b"
    r"|\bcouldn['’]t\s+(?:complete|finish)\s+(?:the|this)\s+review\b"
    r")"
)
_PURE_ACK_BOT_RE = re.compile(
    r"(?i)^(?:got\s+it|on\s+it|i['’]?m\s+on\s+it|working\s+on\s+it|looking\s+(?:at|into)\s+(?:it|this|these)|"
    r"checking\s+now|one\s+sec|sure|okay|ok|thanks|thank\s+you)[.!?\s]*$"
)


def _is_non_review_status_line(line: str) -> bool:
    """True when a single line is a cooldown/skip/error/budget notice rather than a PR review."""
    stripped = _LEADING_MENTION_PREFIX_RE.sub("", (line or "").strip()).strip()
    if not stripped:
        return True
    without_pr = _PR_LINE_PREFIX_RE.sub("", stripped).strip()
    return bool(_NON_REVIEW_STATUS_LINE_RE.search(without_pr))


def _is_non_review_bot_message(content: str) -> bool:
    """True when a bot message is a prompt, skip/cooldown notice, error, or ack rather than a PR review."""
    raw = (content or "").strip()
    if not raw or _is_pure_tag_message(raw):
        return True
    stripped = _LEADING_MENTION_PREFIX_RE.sub("", raw).strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    if any(lowered.startswith(prefix) for prefix in _NON_REVIEW_BOT_PREFIXES):
        return True
    if _NON_REVIEW_BOT_RE.search(stripped):
        return True
    if _PURE_ACK_BOT_RE.fullmatch(stripped):
        return True
    content_lines = [
        ln.strip()
        for ln in stripped.splitlines()
        if ln.strip() and not _is_pure_tag_message(ln) and not _PR_HEADER_ONLY_RE.match(ln)
    ]
    if content_lines and all(_is_non_review_status_line(ln) for ln in content_lines):
        return True
    return False


def _bot_review_messages(messages: list[dict]) -> list[dict]:
    """Return non-status, non-tag bot messages in a thread that represent actual PR reviews."""
    found: list[dict] = []
    for msg in messages:
        author = msg.get("author") or {}
        if not author.get("bot"):
            continue
        content = (msg.get("content") or "").strip()
        if _is_non_review_bot_message(content):
            continue
        found.append(msg)
    return found


def _extract_pr_numbers_from_text(text: str, repository: str, *, allow_hash: bool = False) -> list[int]:
    return extract_pr_numbers_ordered(
        {"content": text},
        repository,
        allow_hash=allow_hash,
        allow_shorthand=True,
    )[:MAX_PRS_PER_MESSAGE]


def _rehydrate_review_thread_rows(
    store: Store,
    *,
    repository: str,
    numbers: list[int],
    channel_id: str,
    message_id: str,
    thread_id: str,
    created_at_iso: str,
    thread_messages: list[dict],
    fallback_reviewed_at_iso: str,
) -> list[dict]:
    from aria.core.tracing import log_decision

    multi_pr = len(numbers) > 1
    for number in numbers:
        bot_msg = _match_bot_review_message(
            thread_messages,
            number,
            multi_pr=multi_pr,
            expected_pr_count=len(numbers),
        )
        reviewed_dt = _message_created_at(bot_msg) if bot_msg else None
        reviewed_iso = iso(reviewed_dt) if reviewed_dt is not None else fallback_reviewed_at_iso
        store.save_review_thread(
            repository=repository,
            number=number,
            channel_id=channel_id,
            message_id=message_id,
            thread_id=thread_id,
            created_at=created_at_iso,
        )
        if bot_msg is not None or reviewed_dt is not None:
            store.mark_review_done(repository, number, reviewed_iso, "")
    log_decision(
        "review_thread_rehydrated",
        "Rehydrated review_threads for thread %s (%s) in channel %s from Discord history",
        thread_id,
        ", ".join(f"#{n}" for n in numbers),
        channel_id,
        attributes={
            "discord.thread_id": str(thread_id),
            "discord.channel_id": str(channel_id),
            "discord.message_id": str(message_id),
            "review.pr_numbers": list(numbers),
            "review.rehydrated": True,
        },
    )
    return [
        rec for rec in store.review_threads_by_discord(thread_id)
        if rec["repository"].lower() == repository.lower()
    ]


def rehydrate_review_thread(
    config: Config,
    store: Store,
    thread_id: str,
    *,
    parent_id: str | None = None,
    now: datetime | None = None,
) -> list[dict]:
    """Rehydrate ``review_threads`` for a Discord thread after a SQLite DB wipe.

    Inspects the thread's parent starter message (``thread_id == starter_message_id``
    for Discord message threads) and the bot's own prior review messages in the thread.
    Returns the rehydrated ``review_threads`` rows for ``config.github_repository``,
    or ``[]`` if the thread is not a review thread / cannot be rehydrated.
    """
    if not is_discord_id(thread_id) or not config.discord_token:
        return []
    moment = now or datetime.now(UTC)
    now_iso = iso(moment)
    repo = config.github_repository

    resolved_parent = str(parent_id or "") if is_discord_id(parent_id) else ""
    thread_name = ""
    if not resolved_parent:
        try:
            channel_info = fetch_channel(thread_id, config.discord_token)
            if isinstance(channel_info, dict):
                raw_parent = str(channel_info.get("parent_id") or "")
                if is_discord_id(raw_parent):
                    resolved_parent = raw_parent
                thread_name = str(channel_info.get("name") or "")
        except Exception as error:
            logging.debug("Could not fetch thread metadata for %s during rehydration: %s", thread_id, error)

    try:
        thread_messages = fetch_recent_messages(thread_id, config.discord_token, limit=50)
    except Exception as error:
        logging.warning("Could not read thread %s messages during review_threads rehydration: %s", thread_id, error)
        thread_messages = []

    starter_msg: dict | None = None
    if is_discord_id(resolved_parent):
        try:
            fetched = fetch_message(resolved_parent, thread_id, config.discord_token)
            if isinstance(fetched, dict) and fetched.get("id"):
                starter_msg = fetched
        except Exception as error:
            logging.debug(
                "Could not fetch starter message %s in parent %s during rehydration: %s",
                thread_id, resolved_parent, error,
            )

    if starter_msg is None:
        # Forum posts (and some thread types) keep the starter message inside the thread itself.
        try:
            fetched = fetch_message(thread_id, thread_id, config.discord_token)
            if isinstance(fetched, dict) and fetched.get("id"):
                starter_msg = fetched
        except Exception as error:
            logging.debug("Could not fetch in-thread starter message %s during rehydration: %s", thread_id, error)

    bot_reviews = _bot_review_messages(thread_messages)
    numbers: list[int] = []
    if starter_msg is not None:
        for num in _extract_pr_numbers_from_text(str(starter_msg.get("content") or ""), repo, allow_hash=False):
            if num not in numbers:
                numbers.append(num)
    for bmsg in bot_reviews:
        for num in _extract_pr_numbers_from_text(str(bmsg.get("content") or ""), repo, allow_hash=True):
            if num not in numbers:
                numbers.append(num)
    if not numbers and bot_reviews and thread_name:
        for num in _extract_pr_numbers_from_text(thread_name, repo, allow_hash=True):
            if num not in numbers:
                numbers.append(num)

    in_review_channel = (
        bool(resolved_parent)
        and (
            config.review_watch_all_channels
            or not config.review_channel_ids
            or resolved_parent in config.review_channel_ids
        )
    )
    if not numbers or (not bot_reviews and not in_review_channel):
        return []

    created_dt = _message_created_at(starter_msg) if starter_msg is not None else None
    created_iso = iso(created_dt) if created_dt is not None else now_iso
    save_channel_id = resolved_parent if is_discord_id(resolved_parent) else thread_id
    save_message_id = str((starter_msg or {}).get("id") or thread_id)
    if not is_discord_id(save_message_id):
        save_message_id = thread_id

    return _rehydrate_review_thread_rows(
        store,
        repository=repo,
        numbers=numbers,
        channel_id=save_channel_id,
        message_id=save_message_id,
        thread_id=thread_id,
        created_at_iso=created_iso,
        thread_messages=thread_messages,
        fallback_reviewed_at_iso=now_iso,
    )


_ASK_FOR_PR_LINK_TEXT = "Which PR should I look at? Drop the BerriAI/litellm pull URL and I'll review it."


def _is_thread_review_ask(config: Config, message: dict) -> bool:
    text = str(message.get("content") or "")
    return (
        asks_for_review(text)
        or wants_recheck(text)
        or mentions_bot_in_text(config, message)
        or replies_to_bot(config, message)
    )


def adopt_thread_for_review(
    config: Config,
    store: Store,
    thread_id: str,
    message: dict,
    *,
    parent_id: str | None = None,
    now: datetime | None = None,
) -> list[dict]:
    """Adopt an untracked thread as the review thread for the PR(s) the message (or thread) names.

    Used when ``rehydrate_review_thread`` finds no prior Aria review. PR numbers come from, in order:
    the message itself (``#123`` too when it asks Aria for a review), then (only for review asks)
    the thread starter and human messages in the thread history, then the thread name.
    A PR that already has a review thread elsewhere is only moved here on an explicit review ask.
    """
    from aria.core.tracing import log_decision
    from aria.pr_review.pr_lookup import PRLookup, find_pr_references, lookup_conversation_prs, message_text

    if not is_discord_id(thread_id):
        return []
    repo = config.github_repository
    review_ask = _is_thread_review_ask(config, message)
    if review_ask:
        lookup = lookup_conversation_prs(
            config,
            {**message, "channel_id": thread_id, "parent_id": parent_id or message.get("parent_id") or ""},
            store=None,
            fetch_recent=fetch_recent_messages,
            fetch_one=fetch_message,
            fetch_chan=fetch_channel,
        )
    else:
        strong = [n for n, is_strong in find_pr_references(message_text(message), repo, allow_bare=False) if is_strong]
        lookup = PRLookup(strong[:MAX_PRS_PER_MESSAGE], "message") if strong else PRLookup()
    message["_pr_lookup"] = lookup
    numbers = list(lookup.numbers)
    found_in = lookup.source or "none"
    numbers = numbers[:MAX_PRS_PER_MESSAGE]
    if not numbers:
        return []

    now_iso = iso(now or datetime.now(UTC))
    save_channel_id = str(parent_id) if is_discord_id(parent_id) else thread_id
    adopted: list[int] = []
    for number in numbers:
        existing = store.review_thread(repo, number)
        if existing and str(existing.get("thread_id") or "") != thread_id and not review_ask:
            continue
        store.save_review_thread(
            repository=repo,
            number=number,
            channel_id=save_channel_id,
            message_id=thread_id,
            thread_id=thread_id,
            created_at=now_iso,
        )
        adopted.append(number)
    if not adopted:
        return []
    log_decision(
        "review_thread_adopted",
        "Adopted thread %s as the review thread for %s (found in %s)",
        thread_id,
        ", ".join(f"#{n}" for n in adopted),
        found_in,
        attributes={
            "discord.thread_id": str(thread_id),
            "discord.channel_id": save_channel_id,
            "review.pr_numbers": adopted,
            "review.adopted_from": found_in,
        },
    )
    return [
        rec for rec in store.review_threads_by_discord(thread_id)
        if rec["repository"].lower() == repo.lower()
    ]


def resolve_thread_review_records(config: Config, store: Store, message: dict) -> list[dict]:
    """Review records for the message's thread: stored, rehydrated from history, or adopted."""
    channel_id = str(message.get("channel_id") or "")
    if not is_discord_id(channel_id):
        return []
    repo = config.github_repository.lower()
    records = [rec for rec in store.review_threads_by_discord(channel_id) if rec["repository"].lower() == repo]
    parent_id = str(message.get("parent_id") or "") or None
    if not records:
        records = rehydrate_review_thread(config, store, channel_id, parent_id=parent_id)
    if not records:
        records = adopt_thread_for_review(config, store, channel_id, message, parent_id=parent_id)
    return records


def _ask_for_pr_link(config: Config, message: dict) -> None:
    from aria.core.tracing import log_decision
    from aria.pr_review.pr_lookup import ambiguous_reply

    channel_id = str(message.get("channel_id") or "")
    message_id = str(message.get("id") or "")
    lookup = message.get("_pr_lookup")
    candidates = list(getattr(lookup, "candidate_numbers", []) or []) if getattr(lookup, "ambiguous", False) else []
    if candidates:
        log_decision(
            "review_thread_ambiguous_pr",
            "Not reviewing in %s yet: several PRs in the conversation (%s); asking which one (message %s)",
            channel_id or "unknown",
            ", ".join(f"#{n}" for n in candidates[:5]),
            message_id or "unknown",
            attributes={"discord.thread_id": channel_id, "review.skip_reason": "ambiguous_pr", "review.pr_candidates": candidates[:5]},
        )
        text = ambiguous_reply(candidates)
    else:
        log_decision(
            "review_thread_needs_pr",
            "Skipping review in thread %s: no PR on record or anywhere in the conversation; asking for the PR link (message %s)",
            channel_id or "unknown",
            message_id or "unknown",
            attributes={"discord.thread_id": channel_id, "review.skip_reason": "missing_pr_url"},
        )
        text = _ASK_FOR_PR_LINK_TEXT
    if is_discord_id(channel_id) and config.discord_token:
        _ack(config, channel_id, message_id or None, message)
        _post(channel_id, config.discord_token, text)


def is_thread_review_request(config: Config, message: dict) -> bool:
    """Deterministic: a thread message that names a BerriAI/litellm PR or explicitly asks Aria to (re)review."""
    from aria.pr_review.pr_lookup import find_pr_references, message_text

    text = str(message.get("content") or "")
    if is_release_watch_text(text) and not asks_for_review(text) and not wants_recheck(text):
        return False
    if any(strong for _n, strong in find_pr_references(message_text(message), config.github_repository, allow_bare=False)):
        return True
    if wants_recheck(text):
        return True
    return mentions_bot_in_text(config, message) and asks_for_review(text)


def handle_thread_review_request(config: Config, store: Store, message: dict) -> str:
    """Review ask inside a thread Aria may not track yet (any channel).

    Reuses the thread as the review thread (stored, rehydrated, or adopted from the message /
    thread history) and runs the normal thread follow-up/recheck flow there. It never starts a
    nested thread. If no PR can be found it replies asking for the PR link. Never calls the router.
    """
    records = resolve_thread_review_records(config, store, message)
    if records:
        handle_thread_message(config, store, message)
        return "handled_in_thread"
    _ask_for_pr_link(config, message)
    return "asked_for_pr_link"


def handle_untracked_thread_message(config: Config, store: Store, message: dict) -> str:
    """Never drop a thread message silently when no PR is known for the thread.

    Release-watch requests register deterministically; review asks get a reply asking
    for the PR link; anything else goes to the message router like a normal message.
    """
    from aria.core.tracing import log_decision

    channel_id = str(message.get("channel_id") or "")
    message_id = str(message.get("id") or "")
    text = str(message.get("content") or "")
    if is_release_watch_request(config, message, in_review_thread=False):
        _ack(config, channel_id, message_id or None, message)
        handle_release_watch_request(config, store, message)
        return "release_watch"
    if asks_for_review(text) or wants_recheck(text):
        _ask_for_pr_link(config, message)
        return "asked_for_pr_link"
    log_decision(
        "review_thread_routed",
        "Skipping review follow-up in thread %s: not a review thread; handing message %s to the message router",
        channel_id or "unknown",
        message_id or "unknown",
        attributes={"discord.thread_id": channel_id, "review.skip_reason": "not_a_review_thread"},
    )
    from aria.core.message_router import route_and_dispatch_message

    route_and_dispatch_message(config, store, channel_id, message)
    return "routed"


def _thread_name_for_plan(pr_numbers: tuple[int, ...] | list[int]) -> str:
    nums = [int(n) for n in pr_numbers]
    if not nums:
        return "PR review"
    if len(nums) == 1:
        return f"PR #{nums[0]}"
    if len(nums) == 2:
        return f"PRs #{nums[0]} and #{nums[1]}"
    if len(nums) == 3:
        return f"PRs #{nums[0]}, #{nums[1]}, and #{nums[2]}"
    return f"PR #{nums[0]} and {len(nums) - 1} more"


def _ensure_plan_thread(
    config: Config,
    store: Store,
    pr_numbers: tuple[int, ...] | list[int],
    channel_id: str,
    message_id: str,
    *,
    reference_prs: tuple[int, ...] | list[int] = (),
) -> str:
    """Create or reuse ONE Discord thread covering only the target PRs in a review plan."""
    repository = config.github_repository
    ref_set = {int(n) for n in reference_prs}
    nums: list[int] = []
    seen: set[int] = set()
    for n in pr_numbers:
        val = int(n)
        if val in ref_set or val in seen:
            continue
        seen.add(val)
        nums.append(val)
    if not nums:
        raise ReviewError("no pull requests in review plan.")
    if len(nums) == 1:
        return _ensure_thread(config, store, nums[0], channel_id, message_id, thread_name=_thread_name_for_plan(nums))
    # Multi-PR request: create ONE thread on the user's message (reusing if already created for this message).
    for num in nums:
        existing = store.review_thread(repository, num)
        if existing and str(existing.get("message_id") or "") == str(message_id):
            thread_id = str(existing["thread_id"])
            now_iso = iso(datetime.now(UTC))
            for other in nums:
                if not store.review_thread(repository, other):
                    store.save_review_thread(
                        repository=repository,
                        number=other,
                        channel_id=channel_id,
                        message_id=message_id,
                        thread_id=thread_id,
                        created_at=now_iso,
                    )
            return thread_id
    if not is_discord_id(channel_id) or not is_discord_id(message_id):
        # Fall back to any existing thread for the first PR if message metadata is missing.
        existing = store.review_thread(repository, nums[0])
        if existing:
            return str(existing["thread_id"])
        raise ReviewError("need a discord channel and message to start a thread.")
    thread_name = _thread_name_for_plan(nums)
    if config.review_dry_run:
        thread_id = f"dry-thread-{'-'.join(str(n) for n in nums[:4])}"
    else:
        created = start_public_thread(channel_id, message_id, config.discord_token, thread_name)
        thread_id = str(created.get("id") or "")
        if not thread_id:
            raise ReviewError("discord did not return a thread id.")
    now_iso = iso(datetime.now(UTC))
    for num in nums:
        if not store.review_thread(repository, num):
            store.save_review_thread(
                repository=repository,
                number=num,
                channel_id=channel_id,
                message_id=message_id,
                thread_id=thread_id,
                created_at=now_iso,
            )
    return thread_id


_CLA_CHECK_RE = re.compile(r"(?i)\b(?:cla|license/cla|claassistant)\b")
_CLA_SIGNED_RE = re.compile(r"(?i)\b(?:all contributors have signed|signed the cla|cla is signed)\b")
_CLA_UNSIGNED_RE = re.compile(r"(?i)\b(?:not signed the cla|please sign the cla|haven't signed the cla)\b")
_ASK_WORKFLOW_RE = re.compile(r"(?i)\b(?:workflow|ci\s+run|github\s+actions|action_required|approve\s+(?:the\s+)?(?:workflow|ci|runs?))\b")
_ASK_LOOK_OR_PICKUP_RE = re.compile(
    r"(?i)\b(?:take\s+a\s+look|pick\s+(?:it|this|them)\s+up|maintainer\s+review|look\s+at|needs?\s+(?:a\s+)?maintainer)\b"
)


def _extract_cla_status(snapshot) -> str | None:
    for run in getattr(snapshot, "check_runs", None) or ():
        if not isinstance(run, dict):
            continue
        name = str(run.get("name") or "")
        if not _CLA_CHECK_RE.search(name):
            continue
        status = str(run.get("status") or "").lower()
        conclusion = str(run.get("conclusion") or "").lower()
        if conclusion in {"success", "neutral", "skipped"}:
            return "CLA check is passing"
        if status and status != "completed":
            return "CLA check is pending"
        if conclusion:
            return "CLA check has not passed yet"
    for comment in reversed(list(getattr(snapshot, "comments", None) or ())):
        if not isinstance(comment, dict):
            continue
        body = str(comment.get("body") or "")
        if not body:
            continue
        if _CLA_SIGNED_RE.search(body):
            return "CLA is signed"
        if _CLA_UNSIGNED_RE.search(body):
            return "CLA still needs a signature"
    return None


def _format_last_activity(updated_at: str) -> str | None:
    raw = str(updated_at or "").strip()
    if not raw:
        return None
    try:
        dt = parse_time(raw)
    except ValueError:
        return None
    return f"{dt.strftime('%b')} {dt.day}"


def _summarize_maintainer_request_status(snapshot) -> dict:
    from aria.pr_review.reviews import summarize_ci, summarize_workflow_runs

    wf_info = summarize_workflow_runs(getattr(snapshot, "workflow_runs", None))
    ci_kind, ci_names = summarize_ci(
        getattr(snapshot, "check_runs", None),
        getattr(snapshot, "combined_state", None),
        workflow_runs=getattr(snapshot, "workflow_runs", None),
    )
    if getattr(snapshot, "merged", False):
        pr_state = "merged"
    elif getattr(snapshot, "draft", False):
        pr_state = "draft"
    else:
        pr_state = str(getattr(snapshot, "state", "open") or "open").lower()
    return {
        "number": int(getattr(snapshot, "number", 0) or 0),
        "state": pr_state,
        "action_required_workflows": tuple(wf_info.get("action_required") or ()),
        "ci_kind": ci_kind,
        "ci_names": tuple(ci_names or ()),
        "cla_status": _extract_cla_status(snapshot),
        "last_activity": _format_last_activity(getattr(snapshot, "updated_at", "")),
    }


def _format_pr_list_phrase(numbers: list[int] | tuple[int, ...]) -> str:
    nums = [int(n) for n in numbers]
    if not nums:
        return "this PR"
    if len(nums) == 1:
        return f"PR #{nums[0]}"
    if len(nums) == 2:
        return f"PRs #{nums[0]} and #{nums[1]}"
    return "PRs " + ", ".join(f"#{n}" for n in nums[:-1]) + f", and #{nums[-1]}"


def _format_status_clause(status: dict) -> str:
    parts: list[str] = []
    state = str(status.get("state") or "open")
    if state == "merged":
        return "already merged"
    if state == "closed":
        return "currently closed"
    if state == "draft":
        parts.append("currently marked as a draft")
    action_req = tuple(status.get("action_required_workflows") or ())
    ci_kind = str(status.get("ci_kind") or "unknown")
    if action_req:
        count = len(action_req)
        parts.append(f"{count} workflow run{'s' if count != 1 else ''} awaiting maintainer approval")
    elif ci_kind == "failing":
        names = [discord_safe(str(n)) for n in (status.get("ci_names") or ())[:2] if str(n).strip()]
        if names:
            parts.append(f"CI failing ({', '.join(names)})")
        else:
            parts.append("CI currently failing")
    elif ci_kind == "pending":
        parts.append("CI currently running")
    elif ci_kind == "green":
        parts.append("CI is green")
    cla = str(status.get("cla_status") or "").strip()
    if cla:
        parts.append(cla)
    last_activity = str(status.get("last_activity") or "").strip()
    if last_activity:
        parts.append(f"last activity {last_activity}")
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def build_maintainer_request_reply(
    plan: ReviewPlan,
    statuses: list[dict] | None = None,
) -> tuple[str, bool]:
    """Draft a short, natural 1-2 sentence reply for a ``maintainer_request`` plan.

    Answers the actual ask first, includes real status from the review bundle when
    available, never mentions ``plan.reference_prs``, and returns ``(text, flagged_maintainer)``.
    """
    ref_set = {int(n) for n in getattr(plan, "reference_prs", ()) or ()}
    target_nums = [int(n) for n in plan.pr_numbers if int(n) not in ref_set]
    target_statuses = [s for s in (statuses or []) if int(s.get("number") or 0) not in ref_set]
    pr_phrase = _format_pr_list_phrase(target_nums)

    if target_statuses and all(s.get("state") == "merged" for s in target_statuses):
        reply = f"{pr_phrase} is already merged, so it doesn't need maintainer action."
        return discord_safe(redact(reply)).strip(), False
    if target_statuses and all(s.get("state") == "closed" for s in target_statuses):
        reply = f"{pr_phrase} is currently closed, so please reopen it if you'd like a maintainer to take a look."
        return discord_safe(redact(reply)).strip(), False

    ask_corpus = " ".join(list(plan.specific_asks or ()) + [str(plan.raw_text or "")])
    wants_workflow = bool(_ASK_WORKFLOW_RE.search(ask_corpus))
    wants_look = bool(_ASK_LOOK_OR_PICKUP_RE.search(ask_corpus))

    if wants_workflow and wants_look:
        first_sentence = f"Flagging a maintainer to approve the workflow runs and take a look at {pr_phrase}."
    elif wants_workflow:
        first_sentence = f"Flagging a maintainer to approve the workflow runs on {pr_phrase}."
    else:
        first_sentence = f"Flagging a maintainer to take a look at {pr_phrase}."

    second_sentence = ""
    if len(target_statuses) == 1:
        clause = _format_status_clause(target_statuses[0])
        if clause:
            second_sentence = f"Current status: {clause}."
    elif len(target_statuses) > 1:
        clauses = []
        for st in target_statuses:
            clause = _format_status_clause(st)
            if clause:
                clauses.append(f"#{int(st['number'])} ({clause})")
        if clauses:
            second_sentence = f"Current status: {'; '.join(clauses)}."

    reply = f"{first_sentence} {second_sentence}".strip() if second_sentence else first_sentence
    return discord_safe(redact(reply)).strip(), True


def handle_maintainer_request(
    config: Config,
    store: Store,
    plan: ReviewPlan,
    *,
    channel_id: str,
    message_id: str,
    thread_id: str | None = None,
    snapshot_fetcher=None,
) -> dict:
    """Acknowledge a maintainer request, attach live PR status when available, and flag a maintainer.

    Does NOT run a full code review and does NOT mark ``last_reviewed_at`` so lifecycle
    polling will not later announce merge/release updates for PRs Aria never reviewed.
    Never pings ``review_maintainer_role_id`` (reserved strictly for verified ``looks good`` reviews).
    """
    from aria.core.tracing import current_span, log_decision

    repository = config.github_repository
    ref_set = {int(n) for n in getattr(plan, "reference_prs", ()) or ()}
    ordered_prs = [int(n) for n in plan.pr_numbers if int(n) not in ref_set]
    if not ordered_prs:
        return {
            "status": "empty",
            "action": "skipped",
            "flagged_maintainer": False,
            "pr_numbers": [],
            "reference_prs": list(plan.reference_prs),
            "reply": "",
            "posted_message_ids": [],
        }

    if is_discord_id(message_id) and all(
        _message_pr_already_done(store, repository, n, message_id) for n in ordered_prs
    ):
        return {
            "status": "duplicate_skipped",
            "action": "skipped",
            "flagged_maintainer": False,
            "pr_numbers": ordered_prs,
            "reference_prs": list(plan.reference_prs),
            "reply": "",
            "posted_message_ids": [],
        }

    if not _claim_plan_post_key(store, channel_id, message_id):
        return {
            "status": "duplicate_skipped",
            "action": "skipped",
            "flagged_maintainer": False,
            "pr_numbers": ordered_prs,
            "reference_prs": list(plan.reference_prs),
            "reply": "",
            "posted_message_ids": [],
        }

    try:
        resolved_thread_id = str(thread_id or "").strip()
        if not resolved_thread_id:
            resolved_thread_id = _ensure_plan_thread(
                config,
                store,
                ordered_prs,
                channel_id,
                message_id,
                reference_prs=plan.reference_prs,
            )

        statuses: list[dict] = []
        fetcher = snapshot_fetcher
        if fetcher is None and config.effective_github_token:
            from aria.pr_review.review_github import gather_snapshot

            fetcher = lambda repo, num: gather_snapshot(repo, num, config.effective_github_token)
        if fetcher is not None:
            for num in ordered_prs:
                try:
                    snap = fetcher(repository, num)
                    if snap is not None:
                        statuses.append(_summarize_maintainer_request_status(snap))
                except Exception as error:
                    logging.warning("Could not fetch PR #%s status for maintainer request: %s", num, error)

        reply_text, flagged_maintainer = build_maintainer_request_reply(plan, statuses)
        action = "flag_maintainer" if flagged_maintainer else "reply"

        posted_ids: list[str] = []
        posted_channel_id = resolved_thread_id
        if config.review_dry_run:
            status = "dry_run"
        else:
            posted_ids, posted_channel_id, post_error = _post_chunks_verified(
                config,
                [reply_text],
                target_id=resolved_thread_id,
                fallback_id=channel_id,
            )
            if not posted_ids:
                _unclaim_plan_post_key(store, channel_id, message_id)
                logging.error(
                    "Maintainer request reply for %s was NOT posted (thread %s): %s",
                    ", ".join(f"#{n}" for n in ordered_prs),
                    resolved_thread_id,
                    post_error or "no message id returned",
                )
                return {
                    "status": "post_failed",
                    "action": action,
                    "flagged_maintainer": flagged_maintainer,
                    "thread_id": resolved_thread_id,
                    "pr_numbers": ordered_prs,
                    "reference_prs": list(plan.reference_prs),
                    "reply": reply_text,
                    "posted_message_ids": [],
                    "error": post_error or "no message id returned",
                }
            status = "posted"

        now_iso = iso(datetime.now(UTC))
        if is_discord_id(channel_id) and is_discord_id(message_id):
            for num in ordered_prs:
                try:
                    store.upsert_review_request(
                        repository=repository,
                        number=num,
                        channel_id=channel_id,
                        message_id=message_id,
                        status="done",
                        source="maintainer_request",
                        now_iso=now_iso,
                    )
                except Exception:
                    logging.warning("Could not record maintainer request for #%s (msg %s)", num, message_id)

        event_name = "review_flagged_maintainer" if flagged_maintainer else "review_maintainer_reply"
        log_decision(
            event_name,
            "Handled maintainer request for %s in %s (action=%s)",
            ", ".join(f"#{n}" for n in ordered_prs),
            posted_channel_id,
            action,
            attributes={
                "discord.channel_id": str(channel_id),
                "discord.thread_id": posted_channel_id,
                "discord.message_id": str(message_id),
                "review.pr_numbers": ordered_prs,
                "review.reference_prs": list(plan.reference_prs),
                "review.action": action,
                "review.flagged_maintainer": flagged_maintainer,
                "review.posted_message_ids": posted_ids,
            },
        )
        current_span().set_attributes({
            "discord.thread_id": posted_channel_id,
            "review.pr_numbers": ordered_prs,
            "review.reference_prs": list(plan.reference_prs),
            "review.action": action,
            "review.flagged_maintainer": flagged_maintainer,
            "review.status": status,
        })
        return {
            "status": status,
            "action": action,
            "flagged_maintainer": flagged_maintainer,
            "thread_id": posted_channel_id,
            "pr_numbers": ordered_prs,
            "reference_prs": list(plan.reference_prs),
            "reply": reply_text,
            "posted_message_ids": posted_ids,
        }
    except Exception:
        _unclaim_plan_post_key(store, channel_id, message_id)
        raise


def _post_chunks_verified(
    config: Config,
    chunks: list[str],
    *,
    target_id: str,
    fallback_id: str | None,
) -> tuple[list[str], str, str]:
    """Post every chunk and return ``(message_ids, channel_posted_in, error)``.

    A chunk only counts as posted when Discord hands back a message id. If nothing
    landed in ``target_id`` (missing/deleted/archived thread, no perms, bad receipt),
    retry the whole reply once in ``fallback_id`` (where the ask was made).
    """
    def _attempt(destination: str) -> tuple[list[str], str]:
        ids: list[str] = []
        for index, chunk in enumerate(chunks):
            try:
                msg = _post(destination, config.discord_token, chunk)
            except Exception as error:
                logging.error(
                    "Discord rejected review chunk %s/%s in %s: %s", index + 1, len(chunks), destination, error,
                )
                return ids, str(error) or type(error).__name__
            msg_id = msg.get("id") if isinstance(msg, dict) else None
            if not is_discord_id(str(msg_id or "")):
                logging.error(
                    "Discord returned no message id for review chunk %s/%s in %s", index + 1, len(chunks), destination,
                )
                return ids, "discord returned no message id"
            ids.append(str(msg_id))
        return ids, ""

    if not chunks:
        return [], target_id, "nothing to post"
    ids, error = _attempt(target_id)
    if ids or not error:
        if error:
            logging.error("Review reply in %s is incomplete (%s/%s chunks): %s", target_id, len(ids), len(chunks), error)
        return ids, target_id, error
    fallback = str(fallback_id or "").strip()
    if not is_discord_id(fallback) or fallback == str(target_id):
        return [], target_id, error
    logging.error("Posting review in thread %s failed (%s); falling back to channel %s", target_id, error, fallback)
    fb_ids, fb_error = _attempt(fallback)
    if fb_ids:
        return fb_ids, fallback, fb_error
    return [], target_id, f"thread: {error}; fallback: {fb_error}"


def _append_tag_line_to_chunks(chunks: list[str], tag: str) -> list[str]:
    """Attach a concise Discord mention/role tag without exceeding the 2000-char limit."""
    clean_tag = (tag or "").strip()
    if not clean_tag:
        return list(chunks)
    if not chunks:
        return [clean_tag]
    updated = list(chunks)
    if len(updated[-1]) + 2 + len(clean_tag) <= 1980:
        updated[-1] = f"{updated[-1]}\n\n{clean_tag}"
    else:
        updated.append(clean_tag)
    return updated


def _message_pr_already_done(store: Store, repository: str, number: int, message_id: str) -> bool:
    """True when this exact Discord message already completed a review for ``number``."""
    if not is_discord_id(message_id):
        return False
    req = store.get_review_request(repository, int(number), str(message_id))
    if req and str(req.get("status") or "") == "done":
        return True
    rec = store.review_thread(repository, int(number))
    if rec and str(rec.get("message_id") or "") == str(message_id) and rec.get("last_reviewed_at"):
        return True
    return False


def execute_review_plan(
    config: Config,
    store: Store,
    plan: ReviewPlan,
    *,
    channel_id: str,
    message_id: str,
    source_map: dict[int, str] | None = None,
    cooldown_map: dict[int, int] | None = None,
    thread_id: str | None = None,
    compose_complete_fn=None,
) -> dict:
    """Execute a planned review sequentially in order and post ONE consolidated reply.

    Span nesting (all children of the active ``pr_review_agent`` span):
    - ``review_pr`` (one child span per PR in ``plan.pr_numbers``, wrapping ``pr_review_session``)
    - ``pr_review_compose`` (one child span for drafting, self-check/edit, and chunking)
    """
    from contextlib import nullcontext
    from aria.core.tracing import (
        AGENT_PR_REVIEW,
        agent_span,
        current_agent_name,
        discord_source_url,
        log_decision,
        truncate_source_title,
    )

    repository = config.github_repository
    ref_set = {int(n) for n in getattr(plan, "reference_prs", ()) or ()}
    ordered_prs = [int(n) for n in plan.pr_numbers if int(n) not in ref_set]
    if not ordered_prs:
        return {"status": "empty", "outcomes": [], "posted_message_ids": []}

    # Durable SQLite dedupe: never re-run or re-post a Discord request already completed.
    if is_discord_id(message_id) and all(
        _message_pr_already_done(store, repository, n, message_id) for n in ordered_prs
    ):
        log_decision(
            "review_plan_duplicate_skipped",
            "Skipping already-completed review request for message %s in channel %s (%s)",
            message_id,
            channel_id or "unknown",
            ", ".join(f"#{n}" for n in ordered_prs),
            attributes={
                "discord.channel_id": str(channel_id),
                "discord.message_id": str(message_id),
                "review.pr_numbers": ordered_prs,
                "review.skip_reason": "already_completed_message",
            },
        )
        return {
            "status": "duplicate_skipped",
            "pr_numbers": ordered_prs,
            "outcomes": [],
            "posted_message_ids": [],
        }

    # Prevent duplicate posting for the same Discord message delivery.
    if not _claim_plan_post_key(store, channel_id, message_id):
        log_decision(
            "review_plan_duplicate_skipped",
            "Skipping duplicate review execution for message %s in channel %s (%s)",
            message_id or "unknown",
            channel_id or "unknown",
            ", ".join(f"#{n}" for n in ordered_prs),
            attributes={
                "discord.channel_id": str(channel_id),
                "discord.message_id": str(message_id),
                "review.pr_numbers": ordered_prs,
                "review.skip_reason": "duplicate_message",
            },
        )
        return {
            "status": "duplicate_skipped",
            "pr_numbers": ordered_prs,
            "outcomes": [],
            "posted_message_ids": [],
        }

    from aria.pr_review.review_llm import ReviewCostTracker, active_cost_tracker
    from aria.core.tracing import current_trace_context, make_run_session_id

    plan_sid = (
        f"{AGENT_PR_REVIEW}:{channel_id or 'plan'}:{message_id}"
        if message_id
        else make_run_session_id(f"{AGENT_PR_REVIEW}:{channel_id or 'plan'}:{ordered_prs[0]}")
    )
    plan_tags = [f"pr:{n}" for n in ordered_prs[:MAX_PRS_PER_PLAN]]
    if channel_id:
        plan_tags.append(f"channel:{channel_id}")
    outer_cm = (
        agent_span(
            AGENT_PR_REVIEW,
            session_id=plan_sid,
            input_value={
                "repository": repository,
                "channel_id": str(channel_id),
                "message_id": str(message_id),
                "pr_numbers": ordered_prs,
                "intent": plan.intent,
            },
            attributes={
                "pr.repository": repository,
                "discord.channel_id": str(channel_id),
                "discord.message_id": str(message_id),
                "review.pr_numbers": ordered_prs,
            },
            source_type="discord",
            source_url=discord_source_url(getattr(config, "discord_guild_id", None), channel_id, message_id),
            source_title=truncate_source_title(
                plan.raw_text,
                fallback=f"PR {', '.join(f'#{n}' for n in ordered_prs)} review",
            ),
            user_id=plan.user_id or None,
            metadata={
                "repository": repository,
                "channel_id": str(channel_id),
                "message_id": str(message_id),
                "pr_numbers": ordered_prs,
            },
            tags=plan_tags,
        )
        if current_agent_name() is None
        else nullcontext()
    )
    outer_tracker = active_cost_tracker()
    # Plan-level total tracker is strictly for tracing/logging (budget_usd=0.0);
    # each PR in the plan receives its own isolated per-PR budget scope.
    plan_cost_tracker = ReviewCostTracker(budget_usd=0.0)

    plan_judge_jobs: list[dict] = []
    plan_trace_id = ""
    try:
        with outer_cm as outer_span:
            active_tid, _ = current_trace_context()
            if active_tid:
                plan_trace_id = active_tid
            try:
                outcome = _execute_review_plan_body(
                    config,
                    store,
                    plan,
                    ordered_prs=ordered_prs,
                    channel_id=channel_id,
                    message_id=message_id,
                    source_map=source_map,
                    cooldown_map=cooldown_map,
                    thread_id=thread_id,
                    compose_complete_fn=compose_complete_fn,
                    plan_cost_tracker=plan_cost_tracker,
                    plan_judge_jobs=plan_judge_jobs,
                )
            finally:
                if outer_tracker is not None:
                    outer_tracker.merge_from(plan_cost_tracker)
            if outer_span is not None:
                plan_outcomes = outcome.get("outcomes") or ()
                total_findings = sum(len(getattr(o, "findings", ()) or ()) for o in plan_outcomes)
                plan_attrs: dict[str, object] = {
                    "review.findings_count": total_findings,
                    "review.code_findings": total_findings > 0,
                }
                if plan_cost_tracker.llm_calls > 0 or plan_cost_tracker.sandbox_runs > 0:
                    plan_attrs.update(plan_cost_tracker.span_attributes())
                outer_span.set_attributes(plan_attrs)
                outer_span.set_output({
                    "status": outcome.get("status"),
                    "thread_id": outcome.get("thread_id"),
                    "pr_numbers": outcome.get("pr_numbers"),
                    "posted_message_ids": outcome.get("posted_message_ids"),
                })
    except Exception:
        _unclaim_plan_post_key(store, channel_id, message_id)
        raise

    if plan_judge_jobs and not config.review_dry_run:
        try:
            from aria.pr_review.trace_judge import launch_trace_judge_background

            for job in plan_judge_jobs:
                launch_trace_judge_background(
                    config,
                    store,
                    repository=repository,
                    pr_number=int(job["pr_number"]),
                    trace_id=str(job.get("trace_id") or plan_trace_id or ""),
                    session_id=str(job.get("session_id") or plan_sid or ""),
                    mode="review",
                    pr_title=str(job.get("pr_title") or ""),
                    verdict=str(job.get("verdict") or ""),
                    findings=list(job.get("findings") or ()),
                    bullets=list(job.get("bullets") or ()),
                    reply_text=str(job.get("reply_text") or ""),
                    files=list(job.get("files") or ()),
                    head_files=dict(job.get("head_files") or {}),
                    post_to_discord=True,
                    review_dry_run=bool(getattr(config, "review_dry_run", False)),
                )
        except Exception as err:
            logging.warning("Trace judge background launch failed for plan: %s", err)

    return outcome


def _execute_review_plan_body(
    config: Config,
    store: Store,
    plan: ReviewPlan,
    *,
    ordered_prs: list[int],
    channel_id: str,
    message_id: str,
    source_map: dict[int, str] | None = None,
    cooldown_map: dict[int, int] | None = None,
    thread_id: str | None = None,
    compose_complete_fn=None,
    plan_cost_tracker=None,
    plan_judge_jobs: list[dict] | None = None,
) -> dict:
    from aria.pr_review.review_llm import ReviewCostTracker, cost_tracking_scope
    from aria.pr_review.reviews import VERDICT_NEEDS_WORK, tag_line
    from aria.core.tracing import (
        OPENINFERENCE_SPAN_KIND_CHAIN,
        child_span,
        current_span,
        log_decision,
    )

    repository = config.github_repository
    per_pr_budget = max(0.0, float(getattr(config, "review_max_cost_usd", 1.0)))
    plan_totals = plan_cost_tracker if plan_cost_tracker is not None else ReviewCostTracker(budget_usd=0.0)
    resolved_thread_id = str(thread_id or "").strip()
    if not resolved_thread_id:
        resolved_thread_id = _ensure_plan_thread(
            config,
            store,
            ordered_prs,
            channel_id,
            message_id,
            reference_prs=getattr(plan, "reference_prs", ()),
        )

    sources = source_map or {}
    cooldowns = cooldown_map or {}
    outcomes: list[PRReviewOutcome] = []
    author_id: str | None = plan.user_id or None

    for idx, number in enumerate(ordered_prs):
        pr_source = sources.get(number, "recheck" if plan.intent == "re_review" else "new")
        with child_span(
            "review_pr",
            kind=OPENINFERENCE_SPAN_KIND_CHAIN,
            input_value={
                "pr_number": number,
                "order_index": idx,
                "total_prs": len(ordered_prs),
                "source": pr_source,
                "specific_asks": list(plan.specific_asks),
            },
            attributes={
                "pr.number": int(number),
                "review.order_index": idx,
                "review.total_prs": len(ordered_prs),
                "review.source": pr_source,
                "discord.thread_id": resolved_thread_id,
            },
        ) as pr_span:
            if number in cooldowns:
                rem = int(cooldowns[number])
                outcome = PRReviewOutcome(
                    number=number,
                    status="cooldown",
                    cooldown_seconds=rem,
                    thread_id=resolved_thread_id,
                )
                outcomes.append(outcome)
                pr_span.set_attributes({"review.status": "cooldown", "review.cooldown_remaining_seconds": rem})
                pr_span.set_output({"pr_number": number, "status": "cooldown", "cooldown_seconds": rem})
                continue

            with cost_tracking_scope(per_pr_budget, reuse_existing=False) as pr_tracker:
                try:
                    res = perform_review(
                        config,
                        store,
                        number,
                        channel_id=channel_id,
                        message_id=message_id or None,
                        source=pr_source,
                        source_title=plan.raw_text or None,
                        post_to_discord=False,
                        specific_asks=plan.specific_asks,
                        total_prs_in_plan=len(ordered_prs),
                        thread_id_override=resolved_thread_id,
                    )
                except Exception as error:
                    logging.exception("Review execution failed for #%s (continuing remaining PRs)", number)
                    _record_request_outcome(
                        store, repository, number, message_id or None,
                        status="failed", error=str(error), increment_attempts=True,
                    )
                    outcome = PRReviewOutcome(
                        number=number,
                        status="error",
                        error_detail=str(error) or "reviewer hit an unexpected error",
                        thread_id=resolved_thread_id,
                    )
                    outcomes.append(outcome)
                    pr_span.set_attributes({"review.status": "error", "review.error": outcome.error_detail[:300]})
                    pr_span.set_output({"pr_number": number, "status": "error", "error": outcome.error_detail[:300]})
                    continue
                finally:
                    plan_totals.merge_from(pr_tracker)

            res = res if isinstance(res, dict) else {}
            res_status = str(res.get("status") or "")
            if res.get("author_id") and not author_id:
                author_id = str(res["author_id"])

            if res_status == "incomplete":
                incomplete_reply = res.get("reply") if isinstance(res.get("reply"), dict) else {
                    "verdict": str(res.get("verdict") or VERDICT_NEEDS_WORK),
                    "findings": [],
                    "review_incomplete": True,
                }
                incomplete_reply = {**incomplete_reply, "review_incomplete": True}
                outcome = PRReviewOutcome(
                    number=number,
                    status="reviewed",
                    title=str(res.get("pr_title") or ""),
                    verdict=str(res.get("verdict") or VERDICT_NEEDS_WORK),
                    ready=False,
                    bullets=tuple(res.get("bullets") or ()),
                    findings=[],
                    head_sha=str(res.get("head_sha") or ""),
                    author_id=res.get("author_id"),
                    model_used=str(res.get("model_used") or ""),
                    fallback_used=bool(res.get("fallback_used", False)),
                    escalated=bool(res.get("escalated", False)),
                    thread_id=resolved_thread_id,
                    snapshot=res.get("snapshot"),
                    files=list(res.get("files") or ()),
                    reply=incomplete_reply,
                )
            elif res_status in {"reviewed", "posted"}:
                verdict_posted = res.get("verdict_posted")
                if verdict_posted is False and res.get("exhausted"):
                    err_detail = str(res.get("detail") or f"review exhausted ({res.get('exhausted')})")
                    outcome = PRReviewOutcome(
                        number=number,
                        status="error",
                        title=str(res.get("pr_title") or ""),
                        error_detail=err_detail,
                        head_sha=str(res.get("head_sha") or ""),
                        model_used=str(res.get("model_used") or ""),
                        fallback_used=bool(res.get("fallback_used", False)),
                        escalated=bool(res.get("escalated", False)),
                        thread_id=resolved_thread_id,
                    )
                else:
                    outcome = PRReviewOutcome(
                        number=number,
                        status="reviewed",
                        title=str(res.get("pr_title") or ""),
                        verdict=str(res.get("verdict") or ""),
                        ready=bool(res.get("ready", False)),
                        bullets=tuple(res.get("bullets") or ()),
                        findings=list(res.get("findings") or ()),
                        head_sha=str(res.get("head_sha") or ""),
                        author_id=res.get("author_id"),
                        model_used=str(res.get("model_used") or ""),
                        fallback_used=bool(res.get("fallback_used", False)),
                        escalated=bool(res.get("escalated", False)),
                        thread_id=resolved_thread_id,
                        snapshot=res.get("snapshot"),
                        files=list(res.get("files") or ()),
                        reply=res.get("reply") if isinstance(res.get("reply"), dict) else None,
                        trace_id=str(res.get("trace_id") or ""),
                        session_id=str(res.get("session_id") or ""),
                        head_files=dict(res.get("head_files") or {}),
                    )
            elif res_status == "cooldown":
                outcome = PRReviewOutcome(
                    number=number,
                    status="cooldown",
                    cooldown_seconds=int(res.get("cooldown_seconds") or 0),
                    error_detail=str(res.get("detail") or ""),
                    thread_id=resolved_thread_id,
                )
            elif res_status == "budget":
                outcome = PRReviewOutcome(
                    number=number,
                    status="budget",
                    error_detail=str(res.get("detail") or "daily review budget exhausted"),
                    thread_id=resolved_thread_id,
                )
            elif res_status == "busy":
                outcome = PRReviewOutcome(
                    number=number,
                    status="error",
                    error_detail=str(res.get("detail") or "already being reviewed"),
                    thread_id=resolved_thread_id,
                )
            else:
                outcome = PRReviewOutcome(
                    number=number,
                    status="error",
                    error_detail=str(res.get("detail") or "reviewer hit an error"),
                    thread_id=resolved_thread_id,
                )
            outcomes.append(outcome)
            pr_has_code_findings = bool(
                outcome.findings
                or (isinstance(outcome.reply, dict) and bool(outcome.reply.get("findings")))
            )
            pr_span.set_attributes({
                "review.status": outcome.status,
                "review.verdict": outcome.verdict,
                "review.findings_count": len(outcome.findings),
                "review.code_findings": pr_has_code_findings,
                "review.status_items_count": max(0, len(outcome.bullets) - len(outcome.findings)),
                "review.model_used": outcome.model_used,
                "review.fallback_used": outcome.fallback_used,
                "review.escalated": outcome.escalated,
            })
            pr_span.set_output({
                "pr_number": number,
                "status": outcome.status,
                "verdict": outcome.verdict,
                "findings_count": len(outcome.findings),
                "code_findings": pr_has_code_findings,
                "error": outcome.error_detail[:200] if outcome.error_detail else "",
            })

    with cost_tracking_scope(per_pr_budget, reuse_existing=False) as compose_tracker:
        try:
            composed = compose_consolidated_review(
                config,
                plan,
                outcomes,
                complete_fn=compose_complete_fn,
            )
        finally:
            plan_totals.merge_from(compose_tracker)
    any_ready = any(o.status == "reviewed" and o.ready for o in outcomes)
    role_id = config.review_maintainer_role_id if any_ready else None
    # Only append tag line if not already addressed at the top or when pinging maintainers for a ready PR.
    tag = tag_line(
        None if (plan.user_id and composed.text.startswith(f"<@{plan.user_id}>")) else author_id,
        role_id,
        ready=any_ready,
    )
    chunks_to_post = _append_tag_line_to_chunks(list(composed.chunks), tag)

    posted_ids: list[str] = []
    posted_channel_id = resolved_thread_id
    if config.review_dry_run:
        log_decision(
            "review_plan_dry_run",
            "Dry run: would post consolidated review for %s in thread %s (%s chunk(s))",
            ", ".join(f"#{n}" for n in ordered_prs),
            resolved_thread_id,
            len(chunks_to_post),
            attributes={
                "discord.thread_id": resolved_thread_id,
                "review.pr_numbers": ordered_prs,
                "review.chunks_planned": len(chunks_to_post),
                "review.dry_run": True,
            },
        )
    else:
        posted_ids, posted_channel_id, post_error = _post_chunks_verified(
            config, chunks_to_post, target_id=resolved_thread_id, fallback_id=channel_id,
        )
        if not posted_ids:
            logging.error(
                "Consolidated review for %s was NOT posted (thread %s, fallback %s): %s",
                ", ".join(f"#{n}" for n in ordered_prs),
                resolved_thread_id,
                channel_id or "none",
                post_error or "no message id returned",
            )
            for outcome in outcomes:
                if outcome.status == "reviewed":
                    _record_request_outcome(
                        store, repository, outcome.number, message_id or None,
                        status="failed", error=f"post failed: {post_error}"[:500], increment_attempts=True,
                    )
            # Let a re-delivery or /recheck retry instead of treating this message as handled.
            _unclaim_plan_post_key(store, channel_id, message_id)
            current_span().set_attributes({
                "discord.thread_id": resolved_thread_id,
                "review.pr_numbers": ordered_prs,
                "review.status": "post_failed",
                "review.post_error": (post_error or "no message id returned")[:300],
                "review.posted_message_ids": [],
                "review.chunks_posted": 0,
            })
            return {
                "status": "post_failed",
                "thread_id": resolved_thread_id,
                "pr_numbers": ordered_prs,
                "outcomes": outcomes,
                "composed": composed,
                "posted_chunks": [],
                "posted_message_ids": [],
                "error": post_error or "no message id returned",
            }

    now_iso = iso(datetime.now(UTC))
    for outcome in outcomes:
        is_incomplete_empty = (
            isinstance(outcome.reply, dict)
            and bool(outcome.reply.get("review_incomplete"))
            and not outcome.findings
            and not outcome.reply.get("findings")
        )
        if outcome.status == "reviewed" and is_incomplete_empty:
            _record_request_outcome(
                store, repository, outcome.number, message_id or None,
                status="incomplete", error="review incomplete: no code-grounded findings", increment_attempts=True,
            )
            continue
        if outcome.status == "reviewed":
            raised_issues = (
                []
                if outcome.ready is True
                else normalize_raised_issues(findings=outcome.findings, bullets=outcome.bullets)
            )
            store.mark_review_done(
                repository,
                outcome.number,
                now_iso,
                outcome.head_sha or "",
                raised_issues=raised_issues,
                verdict=outcome.verdict or None,
            )
            _record_request_outcome(
                store, repository, outcome.number, message_id or None,
                status="done", increment_attempts=True,
            )
            if posted_ids and not config.review_dry_run:
                from aria.pr_review.review_planner import _pr_section

                captured_body = (
                    _pr_section(composed.text, outcome.number, ordered_prs)
                    if len(ordered_prs) > 1 and composed.text
                    else (composed.text or (chunks_to_post[0] if chunks_to_post else ""))
                )
                _capture_posted_review_trace_if_configured(
                    config,
                    store,
                    pr_number=outcome.number,
                    posted_body=captured_body,
                    verdict=outcome.verdict or "",
                    title=outcome.title or "",
                    head_sha=outcome.head_sha or "",
                    files=getattr(outcome, "files", None),
                    model_used=outcome.model_used or "",
                    posted_message_id=posted_ids[0],
                )
                if plan_judge_jobs is not None:
                    plan_judge_jobs.append({
                        "pr_number": outcome.number,
                        "pr_title": outcome.title or "",
                        "trace_id": getattr(outcome, "trace_id", "") or "",
                        "session_id": getattr(outcome, "session_id", "") or "",
                        "verdict": outcome.verdict or "",
                        "findings": list(outcome.findings or ()),
                        "bullets": list(outcome.bullets or ()),
                        "reply_text": captured_body,
                        "files": list(getattr(outcome, "files", ()) or ()),
                        "head_files": dict(getattr(outcome, "head_files", {}) or {}),
                    })
                _trigger_e2e_if_enabled(
                    config,
                    store,
                    pr_number=outcome.number,
                    thread_id=posted_channel_id,
                    review_message_id=posted_ids[0],
                    snapshot=getattr(outcome, "snapshot", None),
                    files=getattr(outcome, "files", None),
                    verdict=outcome.verdict or "",
                    existing_content=chunks_to_post[0] if chunks_to_post else None,
                )
        elif outcome.status in {"error", "budget"}:
            _record_request_outcome(
                store, repository, outcome.number, message_id or None,
                status="failed", error=outcome.error_detail or outcome.status, increment_attempts=True,
            )

    if posted_ids:
        log_decision(
            "review_plan_posted",
            "Posted consolidated review for %s in %s %s (%s/%s chunk(s), message ids %s)",
            ", ".join(f"#{n}" for n in ordered_prs),
            "thread" if posted_channel_id == resolved_thread_id else "fallback channel",
            posted_channel_id,
            len(posted_ids),
            len(chunks_to_post),
            ", ".join(posted_ids),
            attributes={
                "discord.thread_id": resolved_thread_id,
                "discord.posted_channel_id": posted_channel_id,
                "review.pr_numbers": ordered_prs,
                "review.chunks_posted": len(posted_ids),
                "review.posted_message_ids": posted_ids,
                "review.post_fallback_used": posted_channel_id != resolved_thread_id,
                "review.compose_model": composed.model_used,
                "review.compose_fallback_used": composed.fallback_used,
            },
        )
    total_plan_findings = sum(len(o.findings) for o in outcomes)
    current_span().set_attributes({
        "discord.thread_id": resolved_thread_id,
        "discord.posted_channel_id": posted_channel_id,
        "review.pr_numbers": ordered_prs,
        "review.findings_count": total_plan_findings,
        "review.code_findings": total_plan_findings > 0,
        "review.chunks_posted": len(posted_ids),
    })
    return {
        "status": "dry_run" if config.review_dry_run else "posted",
        "thread_id": posted_channel_id,
        "pr_numbers": ordered_prs,
        "outcomes": outcomes,
        "composed": composed,
        "posted_chunks": chunks_to_post,
        "posted_message_ids": posted_ids,
    }


def handle_thread_message(config: Config, store: Store, message: dict) -> None:
    """Answer a follow-up inside a review thread, or re-review when they say they fixed it."""
    from aria.core.tracing import log_decision

    if not config.pr_review_enabled:
        return
    author = message.get("author") or {}
    if author.get("bot") or message.get("webhook_id"):
        return
    channel_id = str(message.get("channel_id") or "")
    skip_reason = thread_message_skip_reason(config, message)
    if skip_reason:
        log_decision(
            "review_thread_skipped",
            "Skipping message in thread %s (%s)",
            channel_id or "unknown",
            skip_reason,
            attributes={
                "discord.thread_id": channel_id,
                "review.skip_reason": skip_reason,
            },
        )
        return
    records = resolve_thread_review_records(config, store, message)
    if not records:
        handle_untracked_thread_message(config, store, message)
        return
    text = message.get("content") or ""
    message_id = str(message.get("id") or "")
    known_nums = [int(rec["number"]) for rec in records]
    from contextlib import nullcontext
    from aria.pr_review.review_llm import active_cost_tracker, cost_tracking_scope
    from aria.core.tracing import (
        AGENT_PR_REVIEW,
        agent_span,
        current_agent_name,
        discord_source_url,
        make_run_session_id,
        truncate_source_title,
    )

    guild_id = str(message.get("guild_id") or getattr(config, "discord_guild_id", None) or "")
    author_id = str((message.get("author") or {}).get("id") or "")
    primary = known_nums[0]
    thread_sid = (
        f"{AGENT_PR_REVIEW}:{config.github_repository}#{primary}:{message_id}"
        if message_id
        else make_run_session_id(f"{AGENT_PR_REVIEW}:{config.github_repository}#{primary}")
    )
    thread_tags = [f"channel:{channel_id}", "mode:followup"] + [f"pr:{n}" for n in known_nums[:MAX_PRS_PER_PLAN]]
    outer_cm = (
        agent_span(
            AGENT_PR_REVIEW,
            session_id=thread_sid,
            input_value={
                "repository": config.github_repository,
                "pr_numbers": known_nums,
                "thread_id": channel_id,
                "content": text[:800],
            },
            attributes={
                "pr.repository": config.github_repository,
                "pr.number": primary,
                "review.pr_numbers": known_nums,
                "discord.thread_id": channel_id,
                "review.mode": "followup",
            },
            source_type="discord",
            source_url=discord_source_url(guild_id, channel_id, message_id),
            source_title=truncate_source_title(text, fallback=f"PR #{primary} review thread"),
            user_id=author_id or None,
            metadata={
                "repository": config.github_repository,
                "pr_numbers": known_nums,
                "thread_id": channel_id,
                "message_id": message_id,
            },
            tags=thread_tags,
        )
        if current_agent_name() is None
        else nullcontext()
    )
    cost_cm = (
        cost_tracking_scope(getattr(config, "review_max_cost_usd", 1.0))
        if active_cost_tracker() is None
        else nullcontext(active_cost_tracker())
    )
    with outer_cm as outer_span:
        with cost_cm as cost_tracker:
            _handle_thread_message_body(config, store, message, channel_id, records, known_nums)
            if outer_span is not None and cost_tracker is not None and cost_tracker.llm_calls > 0:
                outer_span.set_attributes(cost_tracker.span_attributes())


_LOOK_AT_RE = re.compile(r"(?i)\b(?:look\s+at|check\s+out|review|re-?check|take\s+a\s+look)\b")
_THREAD_QUESTION_RE = re.compile(
    r"(?i)(?:\?|\b(?:why|how|what|where|which|should\s+i|can\s+you\s+explain|could\s+you\s+explain|is\s+this|do\s+we\s+need)\b)"
)


@dataclass(frozen=True)
class ThreadDecision:
    action: str  # "silent" | "recheck" | "followup" | "maintainer_request" | "release_watch"
    reason: str
    target_nums: tuple[int, ...] = ()
    trigger_reason: str = ""


def decide_thread_action(
    config: Config,
    message: dict,
    known_nums: list[int] | tuple[int, ...],
    plan,
    *,
    records: list[dict] | None = None,
) -> ThreadDecision:
    """Pure decision helper shared by production thread handling and eval ``thread_followup``."""
    text = str(message.get("content") or "")
    known = [int(n) for n in known_nums]
    effective_records = records if records is not None else [{"number": n} for n in known]
    matched = (
        _mentioned_numbers_in_thread(text, config.github_repository, effective_records)
        if len(effective_records) > 1
        else []
    )
    recheck_by_phrase = wants_recheck(text)
    explicit_bot_mention = mentions_bot_in_text(config, message)
    is_watch_ask = (
        plan.intent == "release_watch"
        or (is_release_watch_text(text) and not asks_for_review(text) and not recheck_by_phrase)
    )
    if is_watch_ask:
        watch_targets = extract_watch_pr_numbers(
            message,
            config.github_repository,
            thread_pr_numbers=known,
        )
        if not watch_targets and plan.pr_numbers:
            watch_targets = list(plan.pr_numbers)
        return ThreadDecision(
            action="release_watch",
            reason=plan.reason or "release_watch",
            target_nums=tuple(watch_targets),
        )
    is_maintainer_ask = (
        plan.intent == "maintainer_request"
        and not recheck_by_phrase
        and not should_override_maintainer_request_to_review(text)
    )
    recheck_by_mention = explicit_bot_mention and (
        asks_for_review(text)
        or bool(matched)
        or bool(_LOOK_AT_RE.search(text))
        or (not _THREAD_QUESTION_RE.search(text) and not (plan.source == "fast_llm" and plan.intent == "other"))
    )
    is_recheck = (
        not is_maintainer_ask
        and (recheck_by_phrase or recheck_by_mention or plan.intent in {"re_review", "review"})
    )
    if not is_recheck and not is_maintainer_ask and (not plan.should_act or plan.intent == "other") and not explicit_bot_mention:
        return ThreadDecision(
            action="silent",
            reason=plan.reason or "thread_not_addressed_to_bot",
        )
    if is_maintainer_ask:
        target_nums = (
            [int(rec["number"]) for rec in matched]
            if matched
            else (list(plan.pr_numbers) if plan.pr_numbers else list(known))
        )
        return ThreadDecision(
            action="maintainer_request",
            reason=plan.reason or "maintainer_request",
            target_nums=tuple(target_nums),
        )
    if is_recheck:
        trigger_reason = (
            "phrase" if recheck_by_phrase
            else ("bot_mention" if recheck_by_mention else f"plan:{plan.intent}")
        )
        lookup = message.get("_pr_lookup")
        lookup_nums = list(getattr(lookup, "numbers", []) or [])
        if lookup_nums:
            target_nums = [n for n in lookup_nums if n in known] or list(known)
        elif plan.pr_numbers:
            target_nums = list(plan.pr_numbers)
        elif matched:
            target_nums = [int(rec["number"]) for rec in matched]
        else:
            target_nums = list(known)
        return ThreadDecision(
            action="recheck",
            reason=trigger_reason,
            target_nums=tuple(target_nums),
            trigger_reason=trigger_reason,
        )
    target_nums = (
        [int(rec["number"]) for rec in matched]
        if matched
        else (list(plan.pr_numbers) if plan.pr_numbers else list(known))
    )
    return ThreadDecision(
        action="followup",
        reason=plan.reason or plan.intent or "followup",
        target_nums=tuple(target_nums),
    )


def _handle_thread_message_body(
    config: Config,
    store: Store,
    message: dict,
    channel_id: str,
    records: list[dict],
    known_nums: list[int],
) -> None:
    from aria.pr_review.review_recheck import recheck_pr_issues
    from aria.core.tracing import current_span, log_decision

    text = message.get("content") or ""
    message_id = str(message.get("id") or "")

    # Deterministic watch registration before any planner or follow-up LLM runs.
    if is_release_watch_request(config, message, in_review_thread=True):
        _ack(config, channel_id, message_id or None, message)
        outcome = handle_release_watch_request(
            config,
            store,
            message,
            thread_pr_numbers=known_nums,
        )
        current_span().set_attributes({
            "discord.thread_id": channel_id,
            "review.plan_intent": "release_watch",
            "review.watch_pr_numbers": list(outcome.get("numbers") or ()),
        })
        return

    thread_history = ""
    if config.review_classify and config.discord_token and is_discord_id(channel_id):
        try:
            thread_history = history_text(fetch_recent_messages(channel_id, config.discord_token, limit=10))
        except Exception:
            thread_history = ""

    plan = plan_review_request(
        config,
        message,
        thread_pr_numbers=known_nums,
        thread_history=thread_history,
    )

    decision = decide_thread_action(config, message, known_nums, plan, records=records)
    if decision.action == "release_watch":
        _ack(config, channel_id, message_id or None, message)
        outcome = handle_release_watch_request(
            config,
            store,
            message,
            thread_pr_numbers=list(decision.target_nums) or known_nums,
        )
        current_span().set_attributes({
            "discord.thread_id": channel_id,
            "review.plan_intent": "release_watch",
            "review.watch_pr_numbers": list(outcome.get("numbers") or ()),
        })
        return
    if decision.action == "silent":
        log_decision(
            "review_thread_skipped",
            "Skipping message in thread %s (%s)",
            channel_id,
            decision.reason,
            attributes={
                "discord.thread_id": channel_id,
                "review.skip_reason": decision.reason,
                "review.plan_intent": plan.intent,
            },
        )
        current_span().set_attributes({
            "discord.thread_id": channel_id,
            "review.skip_reason": decision.reason,
            "review.plan_intent": plan.intent,
        })
        return
    if decision.action == "maintainer_request":
        from dataclasses import replace as _dc_replace

        target_nums = list(decision.target_nums) or list(known_nums)
        resolved_plan = _dc_replace(plan, pr_numbers=tuple(target_nums), intent="maintainer_request")
        _ack(config, channel_id, message_id or None, message)
        handle_maintainer_request(
            config,
            store,
            resolved_plan,
            channel_id=channel_id,
            message_id=message_id,
            thread_id=channel_id,
        )
        return
    if decision.action == "recheck":
        trigger_reason = decision.trigger_reason or decision.reason
        target_nums = list(decision.target_nums) or list(known_nums)
        current_span().set_attributes({
            "review.request_detected": True,
            "review.recheck_trigger": trigger_reason,
            "review.pr_numbers": target_nums,
        })
        log_decision(
            "review_recheck_requested",
            "Re-review requested in thread %s for %s (trigger=%s)",
            channel_id,
            ", ".join(f"#{n}" for n in target_nums),
            trigger_reason,
            attributes={
                "discord.thread_id": channel_id,
                "review.pr_numbers": target_nums,
                "review.recheck_trigger": trigger_reason,
            },
        )
        _ack(config, channel_id, message_id or None, message)
        if len(target_nums) == 1:
            target_num = target_nums[0]
            target_rec = next((rec for rec in records if int(rec["number"]) == target_num), None)
            has_tracked_issues = bool(
                target_rec
                and re.fullmatch(r"[0-9a-f]{40}", str(target_rec.get("head_sha") or "").lower())
                and parse_raised_issues(target_rec)
            )
            if has_tracked_issues:
                recheck_result = recheck_pr_issues(
                    config,
                    store,
                    config.github_repository,
                    target_num,
                    thread_id=channel_id,
                    source="thread_ask",
                )
                if recheck_result.get("ok") or recheck_result.get("skipped") == "already_rechecked":
                    if recheck_result.get("skipped") == "already_rechecked":
                        log_decision(
                            "review_skipped",
                            "PR recheck for #%s skipped in thread %s; already rechecked at head SHA",
                            target_num,
                            channel_id,
                            attributes={
                                "pr.number": int(target_num),
                                "discord.thread_id": channel_id,
                                "review.skip_reason": "already_rechecked",
                            },
                        )
                        current_span().set_attributes({
                            "pr.number": int(target_num),
                            "discord.thread_id": channel_id,
                            "review.skip_reason": "already_rechecked",
                        })
                    return
            kwargs: dict = {"source": "recheck"}
            if is_discord_id(channel_id):
                kwargs["thread_id_override"] = channel_id
            parent_channel = next(
                (str(rec.get("channel_id") or "") for rec in records if is_discord_id(rec.get("channel_id"))),
                channel_id,
            )
            if is_discord_id(parent_channel):
                kwargs["channel_id"] = parent_channel
            resolved_msg_id = message_id if is_discord_id(message_id) else (
                next((str(rec.get("message_id") or "") for rec in records if is_discord_id(rec.get("message_id"))), "")
                if target_rec is None
                else ""
            )
            if is_discord_id(resolved_msg_id):
                kwargs["message_id"] = resolved_msg_id
            if plan.specific_asks:
                kwargs["specific_asks"] = plan.specific_asks
            perform_review(config, store, target_num, **kwargs)
        else:
            from dataclasses import replace as _dc_replace
            from aria.core.tracing import current_agent_name

            resolved_plan = _dc_replace(plan, pr_numbers=tuple(target_nums), intent="re_review")
            in_agent = current_agent_name() is not None
            source_map = {n: "recheck" for n in target_nums}
            worker = _spawn_review(
                target_nums[0],
                lambda: execute_review_plan(
                    config,
                    store,
                    resolved_plan,
                    channel_id=channel_id,
                    message_id=message_id,
                    source_map=source_map,
                    thread_id=channel_id,
                ),
                detached=not in_agent,
            )
            if in_agent and isinstance(worker, threading.Thread):
                worker.join()
        return
    target_num = decision.target_nums[0] if decision.target_nums else int(records[0]["number"])
    record = next((rec for rec in records if int(rec["number"]) == target_num), records[0])
    number = int(record["number"])
    remaining = cooldown_remaining(
        {"last_reviewed_at": record.get("last_followup_at")},
        config.review_followup_cooldown_seconds,
        datetime.now(UTC),
    )
    if remaining:
        log_decision(
            "review_skipped",
            "Skipping follow-up on #%s; cooldown has %ss left",
            number,
            remaining,
            attributes={
                "pr.number": number,
                "discord.thread_id": channel_id,
                "review.skip_reason": "followup_cooldown",
                "review.cooldown_remaining_seconds": int(remaining),
            },
        )
        current_span().set_attributes({
            "pr.number": number,
            "discord.thread_id": channel_id,
            "review.skip_reason": "followup_cooldown",
            "review.cooldown_remaining_seconds": int(remaining),
        })
        return
    day = datetime.now(UTC).date().isoformat()
    if not store.claim_daily_run(day, config.review_daily_run_budget):
        log_decision(
            "review_skipped",
            "Skipping follow-up on #%s in thread %s; daily run budget exhausted",
            number,
            channel_id,
            attributes={
                "pr.number": number,
                "discord.thread_id": channel_id,
                "review.skip_reason": "daily_budget",
            },
        )
        current_span().set_attributes({
            "pr.number": number,
            "discord.thread_id": channel_id,
            "review.skip_reason": "daily_budget",
        })
        _ack(config, channel_id, message_id or None, message)
        _post(channel_id, config.discord_token, "ran out of budget for today. try again tomorrow.")
        return
    _ack(config, channel_id, message_id or None, message)
    try:
        history = thread_history or history_text(fetch_recent_messages(channel_id, config.discord_token, limit=15))
    except Exception:
        logging.warning("Could not read follow-up history for #%s", number)
        history = text
    try:
        followup_kwargs: dict = {"mode": "followup", "history": history, "latest_message": text}
        if plan.specific_asks:
            followup_kwargs["specific_asks"] = plan.specific_asks
        run_review_session(config, store, number, channel_id, **followup_kwargs)
    except Exception:
        logging.exception("Follow-up agent failed for #%s", number)
    store.mark_followup(config.github_repository, number, iso(datetime.now(UTC)))


def handle_review_channel_message(
    config: Config,
    store: Store,
    channel_id: str,
    message: dict,
    *,
    plan_complete_fn=None,
    compose_complete_fn=None,
    snapshot_fetcher=None,
) -> dict:
    """Process a Discord channel message already routed to ``pr_review_agent``.

    Pipeline (nested under ``pr_review_agent``):
    1. ``pr_review_plan`` — classify intent, extract ordered deduped PRs + specific asks.
    2. ``review_pr`` (x N in order) — review each PR sequentially with fault isolation.
    3. ``pr_review_compose`` — draft, self-check/edit, verify coverage, and post ONE reply.
    """
    from contextlib import nullcontext
    from aria.pr_review.review_llm import active_cost_tracker, cost_tracking_scope
    from aria.core.tracing import (
        AGENT_PR_REVIEW,
        agent_span,
        current_agent_name,
        discord_source_url,
        make_run_session_id,
        truncate_source_title,
    )

    message_id = str(message.get("id") or "")
    text = str(message.get("content") or "")
    guild_id = str(message.get("guild_id") or getattr(config, "discord_guild_id", None) or "")
    author_id = str((message.get("author") or {}).get("id") or "")
    ch_sid = (
        f"{AGENT_PR_REVIEW}:{channel_id}:{message_id}"
        if message_id
        else make_run_session_id(f"{AGENT_PR_REVIEW}:{channel_id}")
    )
    outer_cm = (
        agent_span(
            AGENT_PR_REVIEW,
            session_id=ch_sid,
            input_value={"channel_id": str(channel_id), "message_id": message_id, "content": text[:800]},
            attributes={
                "discord.channel_id": str(channel_id),
                "discord.message_id": message_id,
                "pr.repository": config.github_repository,
            },
            source_type="discord",
            source_url=discord_source_url(guild_id, channel_id, message_id),
            source_title=truncate_source_title(text, fallback=f"PR review request in #{channel_id}"),
            user_id=author_id or None,
            metadata={
                "repository": config.github_repository,
                "channel_id": str(channel_id),
                "message_id": message_id,
            },
            tags=[f"channel:{channel_id}"],
        )
        if current_agent_name() is None
        else nullcontext()
    )
    cost_cm = (
        cost_tracking_scope(getattr(config, "review_max_cost_usd", 1.0))
        if active_cost_tracker() is None
        else nullcontext(active_cost_tracker())
    )
    with outer_cm as outer_span:
        with cost_cm as cost_tracker:
            outcome = _handle_review_channel_message_body(
                config,
                store,
                channel_id,
                message,
                plan_complete_fn=plan_complete_fn,
                compose_complete_fn=compose_complete_fn,
                snapshot_fetcher=snapshot_fetcher,
            )
            if outer_span is not None:
                if cost_tracker is not None and cost_tracker.llm_calls > 0:
                    outer_span.set_attributes(cost_tracker.span_attributes())
                outer_span.set_output(outcome)
            return outcome


def _handle_review_channel_message_body(
    config: Config,
    store: Store,
    channel_id: str,
    message: dict,
    *,
    plan_complete_fn=None,
    compose_complete_fn=None,
    snapshot_fetcher=None,
) -> dict:
    from aria.core.tracing import current_agent_name, current_span, log_decision

    message_id = str(message.get("id") or "")
    plan = plan_review_request(
        config,
        message,
        complete_fn=plan_complete_fn,
    )
    asked = bool(plan.should_act)
    numbers = list(plan.pr_numbers)
    lookup = None
    if asked and not numbers:
        from dataclasses import replace as _replace

        from aria.pr_review.pr_lookup import ambiguous_reply, lookup_conversation_prs

        lookup = lookup_conversation_prs(
            config,
            {**message, "channel_id": channel_id},
            store=store,
            fetch_recent=fetch_recent_messages,
            fetch_one=fetch_message,
            fetch_chan=fetch_channel,
            history_limit=25,
        )
        if lookup.numbers:
            numbers = list(lookup.numbers)
            plan = _replace(plan, pr_numbers=tuple(numbers))
            logging.info(
                "Review ask %s in channel %s had no PR link; using %s from %s",
                message_id, channel_id, ", ".join(f"#{n}" for n in numbers), lookup.source,
            )
    if asked and not numbers:
        _ack(config, channel_id, message_id, message)
        if lookup is not None and lookup.ambiguous:
            reply = ambiguous_reply(lookup.candidate_numbers)
            skip_reason = "ambiguous_pr"
        else:
            reply = "Drop the BerriAI/litellm pull URL and I'll open a review thread."
            skip_reason = "missing_pr_url"
        logging.info("Review ask %s in channel %s: no single PR found (%s); asking", message_id, channel_id, skip_reason)
        _post(channel_id, config.discord_token, reply)
        outcome = {
            "asked": True,
            "numbers": [],
            "planned": [],
            "skipped": [],
            "prompted_for_url": True,
            "plan": plan.to_dict(),
        }
        current_span().set_attributes({
            "review.request_detected": True,
            "review.pr_numbers": [],
            "review.skip_reason": skip_reason,
        })
        return outcome

    if (
        asked
        and plan.intent == "maintainer_request"
        and numbers
        and not should_override_maintainer_request_to_review(plan.raw_text)
    ):
        _ack(config, channel_id, message_id, message)
        req_outcome = handle_maintainer_request(
            config,
            store,
            plan,
            channel_id=channel_id,
            message_id=message_id,
            snapshot_fetcher=snapshot_fetcher,
        )
        return {
            "asked": True,
            "numbers": numbers,
            "planned": list(req_outcome.get("pr_numbers") or []),
            "skipped": [],
            "action": req_outcome.get("action"),
            "flagged_maintainer": bool(req_outcome.get("flagged_maintainer")),
            "thread_id": req_outcome.get("thread_id"),
            "reply": req_outcome.get("reply") or "",
            "posted_message_ids": list(req_outcome.get("posted_message_ids") or []),
            "plan": plan.to_dict(),
        }

    planned: list[tuple[int, dict | None]] = []
    skipped: list[dict] = []
    cooldown_map: dict[int, int] = {}
    for number in numbers:
        if _message_pr_already_done(store, config.github_repository, number, message_id):
            log_decision(
                "review_skipped",
                "Skipping #%s in channel %s; message %s was already reviewed",
                number,
                channel_id,
                message_id,
                attributes={
                    "pr.number": int(number),
                    "discord.channel_id": str(channel_id),
                    "discord.message_id": str(message_id),
                    "review.skip_reason": "already_completed_message",
                },
            )
            skipped.append({"pr_number": int(number), "reason": "already_completed_message"})
            continue
        record = store.review_thread(config.github_repository, number)
        if record:
            remaining = cooldown_remaining(record, config.review_cooldown_seconds, datetime.now(UTC))
            if remaining:
                log_decision(
                    "review_skipped",
                    "Skipping #%s in channel %s; cooldown has %ss left",
                    number,
                    channel_id,
                    remaining,
                    attributes={
                        "pr.number": int(number),
                        "discord.channel_id": str(channel_id),
                        "review.skip_reason": "cooldown",
                        "review.cooldown_remaining_seconds": int(remaining),
                    },
                )
                skipped.append({"pr_number": int(number), "reason": "cooldown", "remaining_seconds": int(remaining)})
                cooldown_map[number] = int(remaining)
                continue
        planned.append((number, record))

    if not planned:
        skip_reason = skipped[0]["reason"] if skipped else ("not_a_review_request" if not asked else "no_prs_planned")
        current_span().set_attributes({
            "review.request_detected": bool(asked),
            "review.pr_numbers": list(numbers),
            "review.planned_prs": [],
            "review.skipped_prs": skipped,
            "review.skip_reason": skip_reason,
        })
        return {
            "asked": asked,
            "numbers": numbers,
            "planned": [],
            "skipped": skipped,
            "skip_reason": skip_reason,
            "plan": plan.to_dict(),
        }

    now_iso = iso(datetime.now(UTC))
    if is_discord_id(channel_id) and is_discord_id(message_id):
        for number, record in planned:
            try:
                store.upsert_review_request(
                    repository=config.github_repository,
                    number=number,
                    channel_id=channel_id,
                    message_id=message_id,
                    status="pending",
                    source="recheck" if record else "new",
                    now_iso=now_iso,
                )
            except Exception:
                logging.warning("Could not persist review request for #%s (msg %s)", number, message_id)

    _ack(config, channel_id, message_id, message)
    in_agent = current_agent_name() is not None
    source_map = {
        int(number): ("recheck" if record else ("recheck" if plan.intent == "re_review" else "new"))
        for number, record in planned
    }
    first_pr = int(planned[0][0])
    worker = _spawn_review(
        first_pr,
        lambda: execute_review_plan(
            config,
            store,
            plan,
            channel_id=channel_id,
            message_id=message_id,
            source_map=source_map,
            cooldown_map=cooldown_map,
            compose_complete_fn=compose_complete_fn,
        ),
        detached=not in_agent,
    )
    if in_agent and isinstance(worker, threading.Thread):
        worker.join()

    planned_nums = [int(n) for n, _ in planned]
    current_span().set_attributes({
        "review.request_detected": bool(asked),
        "review.pr_numbers": list(numbers),
        "review.planned_prs": planned_nums,
        "review.skipped_prs": skipped,
    })
    return {
        "asked": asked,
        "numbers": numbers,
        "planned": planned_nums,
        "skipped": skipped,
        "plan": plan.to_dict(),
    }


def handle_channel_message(config: Config, store: Store, channel_id: str, message: dict) -> None:
    """Route a channel message through the single message router (PR review or support)."""
    from aria.core.message_router import route_and_dispatch_message

    route_and_dispatch_message(config, store, channel_id, message)


def _answer_if_decided(config: Config, channel_id: str, message: dict) -> None:
    """Delegate support Q&A to ``support_agent`` when enabled and allowlisted."""
    from aria.support.support_agent import handle_routed_message as handle_support

    handle_support(config, None, channel_id, message)


def _routed_complete(config, tier, *, session_id):
    def complete(system, body):
        from aria.core.routing import complete_auto
        from aria.core.tracing import AGENT_SUPPORT

        return complete_auto(config, [
            {"role": "system", "content": system},
            {"role": "user", "content": body},
        ], session_id=session_id, tier=tier, agent=AGENT_SUPPORT)
    return complete


def _message_created_at(message: dict) -> datetime | None:
    raw_ts = message.get("timestamp")
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            return parse_time(raw_ts)
        except ValueError:
            pass
    mid = str(message.get("id") or "")
    if is_discord_id(mid) and int(mid) >= (1 << 22):
        ts_ms = (int(mid) >> 22) + _DISCORD_EPOCH_MS
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
    return None


_NON_REVIEW_BOT_PREFIXES = (
    "checked recently",
    "ran out of budget",
    "already checking",
    "couldn't ",
    "i couldn't finish this review",
    "the reviewer hit an error",
    "which pr should i review",
    "which pr should i look at",
    "not commenting again yet",
    "run /recheck inside",
    "flagging a maintainer to ",
)


def _pr_section_in_bot_message(content: str, number: int) -> str | None:
    """Return the slice of a bot message talking about ``number``, or None if not referenced."""
    text = (content or "").strip()
    if not text:
        return None
    header_or_entry_re = re.compile(
        rf"(?im)^\s*(?:[-*•]\s*)?\*{{0,2}}\s*(?:PR\s*)?#{number}\s*\*{{0,2}}\s*(?:[:\-–—]|$)"
    )
    match = header_or_entry_re.search(text)
    if match is None:
        pr_ref_re = re.compile(rf"(?i)(?:/pull/{number}(?=\b|/|$)|\bpr\s+#?{number}\b|#{number}\b)")
        match = pr_ref_re.search(text)
    if match is None:
        return None
    other_pr_re = re.compile(r"(?im)^\s*(?:\*{0,2}\s*PR\s*#\d+\s*\*{0,2}\s*(?::|$)|PR\s*#\d+\s*:)")
    line_start = text.rfind("\n", 0, match.start()) + 1
    line_end = text.find("\n", match.end())
    if line_end == -1:
        line_end = len(text)
    first_line = text[line_start:line_end]
    # Single-line consolidated status entry like `PR #59493: Checked recently; try again in 10m.`
    if re.match(rf"(?i)^\s*(?:[-*•]\s*)?\*{{0,2}}\s*(?:PR\s*)?#{number}\s*\*{{0,2}}\s*[:\-–—]\s*\S", first_line):
        return first_line.strip()
    # Multi-line section starting at `**PR #59493**` up to the next PR section header.
    if _PR_HEADER_ONLY_RE.match(first_line):
        next_header = other_pr_re.search(text, line_end)
        end = next_header.start() if next_header else len(text)
        return text[line_start:end].strip()
    return text


def _message_reviews_pr(content: str, number: int) -> bool:
    """True when ``content`` contains an actual review (not a skip/cooldown/error notice) for ``number``."""
    section = _pr_section_in_bot_message(content, number)
    if section is None:
        return False
    return not _is_non_review_bot_message(section)


def _match_bot_review_message(
    messages: list[dict],
    number: int,
    *,
    multi_pr: bool,
    expected_pr_count: int = 1,
) -> dict | None:
    """Return the newest bot review message for ``number`` in ``messages``, or None."""
    bot_msgs = _bot_review_messages(messages)
    if not bot_msgs:
        return None
    fallback_msgs: list[dict] = []
    for msg in bot_msgs:
        content = (msg.get("content") or "").strip()
        section = _pr_section_in_bot_message(content, number)
        if section is not None:
            if not _is_non_review_bot_message(section):
                return msg
            continue
        fallback_msgs.append(msg)
    if not fallback_msgs:
        return None
    if not multi_pr:
        return fallback_msgs[0]
    if len(fallback_msgs) >= max(2, int(expected_pr_count)):
        return fallback_msgs[0]
    return None


def _thread_messages_cached(
    config: Config,
    thread_id: str,
    cache: dict[str, list[dict]],
) -> list[dict]:
    if not is_discord_id(thread_id) or not config.discord_token:
        return []
    messages = cache.get(thread_id)
    if messages is None:
        try:
            messages = fetch_recent_messages(thread_id, config.discord_token, limit=50)
        except Exception:
            messages = []
        cache[thread_id] = messages
    return messages


def _bot_review_message_in_thread(
    config: Config,
    thread_id: str,
    number: int,
    *,
    multi_pr: bool,
    cache: dict[str, list[dict]],
    expected_pr_count: int = 1,
) -> dict | None:
    """Fetch (cached) Discord thread history and return a bot review message for ``number``, if any."""
    messages = _thread_messages_cached(config, thread_id, cache)
    return _match_bot_review_message(
        messages,
        number,
        multi_pr=multi_pr,
        expected_pr_count=expected_pr_count,
    )


def _thread_already_has_bot_review(
    config: Config,
    thread_id: str,
    number: int,
    *,
    multi_pr: bool,
    cache: dict[str, list[dict]],
    expected_pr_count: int = 1,
) -> bool:
    """Check Discord thread history so boot recovery never duplicates a review after a DB reset."""
    return _bot_review_message_in_thread(
        config,
        thread_id,
        number,
        multi_pr=multi_pr,
        cache=cache,
        expected_pr_count=expected_pr_count,
    ) is not None


def _bot_review_message_in_channel(
    channel_messages: list[dict] | None,
    number: int,
    *,
    message_id: str,
    multi_pr: bool,
) -> dict | None:
    """Fallback scan of parent-channel messages for a bot review referencing ``number`` or replying to ``message_id``."""
    if not channel_messages:
        return None
    for msg in _bot_review_messages(channel_messages):
        content = (msg.get("content") or "").strip()
        if _message_reviews_pr(content, number):
            return msg
        ref = msg.get("message_reference") or {}
        if not multi_pr and is_discord_id(message_id) and str(ref.get("message_id") or "") == message_id:
            return msg
    return None


def _extract_review_sha(content: str) -> str:
    match = _REVIEW_SHA_RE.search(content or "")
    return match.group(1).lower() if match else ""


def _fetch_pr_head_sha(
    config: Config,
    number: int,
    *,
    pull_fetcher=None,
    cache: dict[int, str] | None = None,
) -> str:
    if cache is not None and number in cache:
        return cache[number]
    head_sha = ""
    try:
        if pull_fetcher is not None:
            pr = pull_fetcher(config.github_repository, number)
        elif config.effective_github_token:
            pr = fetch_pull_request(config.github_repository, number, config.effective_github_token)
        else:
            pr = None
        if isinstance(pr, dict):
            head = pr.get("head")
            if isinstance(head, dict) and isinstance(head.get("sha"), str):
                head_sha = head["sha"].strip()
            elif isinstance(pr.get("head_sha"), str):
                head_sha = pr["head_sha"].strip()
    except Exception:
        head_sha = ""
    if cache is not None:
        cache[number] = head_sha
    return head_sha


def reconcile_review_from_discord(
    config: Config,
    store: Store,
    number: int,
    *,
    channel_id: str,
    message_id: str,
    thread_id: str | None = None,
    candidate_numbers: list[int] | None = None,
    channel_messages: list[dict] | None = None,
    thread_msg_cache: dict[str, list[dict]] | None = None,
    head_sha_cache: dict[int, str] | None = None,
    pull_fetcher=None,
    created_at: datetime | None = None,
    now: datetime | None = None,
) -> dict | None:
    """Self-heal review state from Discord thread/channel history (``channel_self_heal``).

    When the SQLite DB is wiped on deploy, Discord still holds the review thread
    (whose ID equals the starter ``message_id`` even when ``GET /channels/{id}/messages``
    omits the ``thread`` object) and Aria's prior review message(s). Scanning the
    thread and channel history before re-reviewing ensures boot recovery never
    posts a duplicate review.
    """
    repo = config.github_repository
    moment = now or datetime.now(UTC)
    now_iso = iso(moment)
    cache = thread_msg_cache if thread_msg_cache is not None else {}

    existing_thread = store.review_thread(repo, number)
    resolved_thread_id = ""
    for candidate in (
        thread_id,
        existing_thread.get("thread_id") if existing_thread else None,
        message_id,
    ):
        if is_discord_id(candidate):
            resolved_thread_id = str(candidate)
            break

    nums = list(candidate_numbers) if candidate_numbers else [int(number)]
    multi_pr = len(nums) > 1
    expected_count = max(1, len(nums))

    bot_msg = None
    matched_in_thread = False
    if resolved_thread_id:
        bot_msg = _bot_review_message_in_thread(
            config,
            resolved_thread_id,
            number,
            multi_pr=multi_pr,
            cache=cache,
            expected_pr_count=expected_count,
        )
        matched_in_thread = bot_msg is not None

    if bot_msg is None and channel_messages:
        bot_msg = _bot_review_message_in_channel(
            channel_messages,
            number,
            message_id=message_id,
            multi_pr=multi_pr,
        )

    if bot_msg is None:
        return None

    bot_ts = _message_created_at(bot_msg)
    if (
        not matched_in_thread
        and created_at is not None
        and bot_ts is not None
        and bot_ts < created_at - timedelta(seconds=5)
    ):
        return None

    current_head_sha = _fetch_pr_head_sha(
        config,
        number,
        pull_fetcher=pull_fetcher,
        cache=head_sha_cache,
    )
    embedded_sha = _extract_review_sha(str(bot_msg.get("content") or ""))
    if embedded_sha and current_head_sha and not current_head_sha.lower().startswith(embedded_sha):
        return None

    created_iso = iso(created_at) if created_at is not None else (
        existing_thread["created_at"] if existing_thread and existing_thread.get("created_at") else now_iso
    )
    reviewed_iso = iso(bot_ts) if bot_ts is not None else now_iso
    save_channel = channel_id if is_discord_id(channel_id) else (
        existing_thread["channel_id"] if existing_thread and is_discord_id(existing_thread.get("channel_id")) else resolved_thread_id
    )
    save_message = message_id if is_discord_id(message_id) else (
        existing_thread["message_id"] if existing_thread and is_discord_id(existing_thread.get("message_id")) else resolved_thread_id
    )
    save_thread = resolved_thread_id if matched_in_thread and is_discord_id(resolved_thread_id) else (
        existing_thread["thread_id"] if existing_thread and is_discord_id(existing_thread.get("thread_id")) else save_channel
    )

    try:
        if is_discord_id(save_channel) and is_discord_id(save_message) and is_discord_id(save_thread):
            store.save_review_thread(
                repository=repo,
                number=number,
                channel_id=save_channel,
                message_id=save_message,
                thread_id=save_thread,
                created_at=created_iso,
            )
            store.mark_review_done(repo, number, reviewed_iso, current_head_sha)
            store.upsert_review_request(
                repository=repo,
                number=number,
                channel_id=save_channel,
                message_id=save_message,
                status="done",
                source="channel_self_heal",
                now_iso=now_iso,
            )
        else:
            _record_request_outcome(store, repo, number, save_message, status="done")
        logging.info(
            "Self-healed review_threads for #%s from existing bot review in %s %s "
            "(channel=%s, starter=%s, reviewed_at=%s, head_sha=%s, via=channel_self_heal); "
            "skipping duplicate recovery",
            number,
            "thread" if matched_in_thread else "channel",
            save_thread,
            save_channel,
            save_message,
            reviewed_iso,
            current_head_sha[:7] if current_head_sha else "unknown",
        )
    except Exception:
        logging.warning("Could not persist self-healed review state for #%s in %s", number, save_thread)

    return {
        "number": int(number),
        "thread_id": save_thread,
        "reviewed_at": reviewed_iso,
        "head_sha": current_head_sha,
        "bot_message_id": str(bot_msg.get("id") or ""),
        "via": "channel_self_heal",
    }


def recover_pending_reviews(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    lookback_hours: int = _RECOVERY_LOOKBACK_HOURS,
    max_attempts: int = _RECOVERY_MAX_ATTEMPTS,
    scan_channels: bool = True,
    pull_fetcher=None,
) -> list[int]:
    """Retry pending/failed review requests from roughly the last 24h without duplicating completed reviews.

    Also recovers interrupted pre-migration review threads (``last_reviewed_at IS NULL``)
    and unreviewed PR review requests posted in watched channels within the lookback window.
    Before re-reviewing, scans thread and channel history (``channel_self_heal``) for an
    existing Aria review message for each PR (and head SHA) and marks it done instead of
    reposting.
    """
    if not config.pr_review_enabled:
        return []
    moment = now or datetime.now(UTC)
    cutoff = moment - timedelta(hours=max(1, int(lookback_hours)))
    cutoff_iso = iso(cutoff)
    now_iso = iso(moment)
    repo = config.github_repository
    thread_msg_cache: dict[str, list[dict]] = {}
    head_sha_cache: dict[int, str] = {}
    channel_msg_cache: dict[str, list[dict]] = {}
    msg_titles: dict[str, str] = {}
    msg_candidates: dict[str, list[int]] = {}

    # 1. Any review_threads created in the last 24h that never finished (e.g. mid-review restart).
    for row in store.incomplete_review_threads(repo, since_iso=cutoff_iso):
        if is_discord_id(row.get("channel_id")) and is_discord_id(row.get("message_id")):
            existing_req = store.get_review_request(repo, int(row["number"]), str(row["message_id"]))
            if existing_req and str(existing_req.get("status") or "") == "done":
                continue
            try:
                store.upsert_review_request(
                    repository=repo,
                    number=int(row["number"]),
                    channel_id=str(row["channel_id"]),
                    message_id=str(row["message_id"]),
                    status="pending",
                    source="recovery",
                    now_iso=now_iso,
                )
            except Exception:
                logging.warning("Could not enqueue incomplete review thread #%s", row.get("number"))

    # 2. Recent channel messages in the last 24h that were never reviewed (e.g. crashed before DB save).
    if scan_channels and config.discord_token:
        for channel_id in config.review_channel_ids:
            try:
                recent = fetch_recent_messages(channel_id, config.discord_token, limit=50)
            except (TransientAPIError, RuntimeError) as error:
                logging.warning(
                    "Could not scan recent review messages in channel %s on boot: %s",
                    channel_id, error,
                )
                continue
            recent.sort(key=lambda item: int(item["id"]) if is_discord_id(item.get("id")) else 0)
            channel_msg_cache[channel_id] = recent
            for message in recent:
                author = message.get("author") or {}
                if author.get("bot") or message.get("webhook_id"):
                    continue
                msg_id = str(message.get("id") or "")
                if not is_discord_id(msg_id):
                    continue
                created_at = _message_created_at(message)
                if created_at is not None and created_at < cutoff:
                    continue
                text = message.get("content") or ""
                if not explicit_review(text, repo):
                    continue
                candidate_numbers = should_review_message(
                    message, repo, require_ask=False, allow_shorthand=True,
                )
                if not candidate_numbers:
                    continue
                msg_titles[msg_id] = text
                msg_candidates[msg_id] = list(candidate_numbers)
                msg_thread = message.get("thread") or {}
                msg_thread_id = str(msg_thread.get("id") or "") or msg_id
                unreviewed: list[int] = []
                for number in candidate_numbers:
                    existing_thread = store.review_thread(repo, number)
                    if existing_thread and existing_thread.get("last_reviewed_at"):
                        continue
                    existing_req = store.get_review_request(repo, number, msg_id)
                    if existing_req and existing_req.get("status") == "done":
                        continue
                    healed = reconcile_review_from_discord(
                        config,
                        store,
                        number,
                        channel_id=channel_id,
                        message_id=msg_id,
                        thread_id=msg_thread_id,
                        candidate_numbers=candidate_numbers,
                        channel_messages=recent,
                        thread_msg_cache=thread_msg_cache,
                        head_sha_cache=head_sha_cache,
                        pull_fetcher=pull_fetcher,
                        created_at=created_at,
                        now=moment,
                    )
                    if healed is not None:
                        continue
                    unreviewed.append(number)
                if not unreviewed:
                    continue
                try:
                    asked, _ = message_decision(config, message, emit_agent_span=False)
                except Exception:
                    logging.warning("Boot recovery classification failed for msg %s", msg_id)
                    asked = False
                if not asked:
                    continue
                for number in unreviewed:
                    try:
                        store.upsert_review_request(
                            repository=repo,
                            number=number,
                            channel_id=channel_id,
                            message_id=msg_id,
                            status="pending",
                            source="recovery",
                            now_iso=now_iso,
                        )
                    except Exception:
                        logging.warning("Could not enqueue recovered review #%s (msg %s)", number, msg_id)

    # 3. Replay all pending/failed requests from the last 24h without duplicating finished reviews.
    pending = store.pending_review_requests(repo, since_iso=cutoff_iso, max_attempts=max_attempts)
    queued: list[int] = []
    seen_numbers: set[int] = set()
    for req in pending:
        number = int(req["number"])
        msg_id = str(req["message_id"])
        ch_id = str(req["channel_id"])
        existing_thread = store.review_thread(repo, number)
        if existing_thread and existing_thread.get("last_reviewed_at"):
            if req.get("source") in {"new", "recovery"} or existing_thread["last_reviewed_at"] >= req["created_at"]:
                _record_request_outcome(store, repo, number, msg_id, status="done")
                continue
        req_created_dt = None
        if isinstance(req.get("created_at"), str) and req["created_at"]:
            try:
                req_created_dt = parse_time(req["created_at"])
            except ValueError:
                req_created_dt = None
        if config.discord_token and req.get("source") in {"new", "recovery"}:
            healed = reconcile_review_from_discord(
                config,
                store,
                number,
                channel_id=ch_id,
                message_id=msg_id,
                thread_id=(existing_thread.get("thread_id") if existing_thread else None) or msg_id,
                candidate_numbers=msg_candidates.get(msg_id),
                channel_messages=channel_msg_cache.get(ch_id),
                thread_msg_cache=thread_msg_cache,
                head_sha_cache=head_sha_cache,
                pull_fetcher=pull_fetcher,
                created_at=req_created_dt,
                now=moment,
            )
            if healed is not None:
                continue
        if number in seen_numbers:
            continue
        seen_numbers.add(number)
        queued.append(number)
        req_title = msg_titles.get(msg_id)
        req_candidates = msg_candidates.get(msg_id)
        _spawn_review(
            number,
            lambda number=number, ch_id=ch_id, msg_id=msg_id, req_title=req_title, req_candidates=req_candidates: perform_review(
                config,
                store,
                number,
                channel_id=ch_id,
                message_id=msg_id,
                source="recovery",
                source_title=req_title,
                candidate_numbers=req_candidates,
            ),
            detached=True,
        )
    if queued:
        logging.info(
            "Recovered %d pending/failed PR review request(s) from the last %dh: %s",
            len(queued),
            lookback_hours,
            ", ".join(f"#{n}" for n in queued),
        )
    return queued


def poll_review_channels(config: Config, store: Store) -> None:
    """Read new messages in the review channels. The first poll does not backfill."""
    if not config.pr_review_enabled:
        return
    for channel_id in config.review_channel_ids:
        cursor = store.review_cursor(channel_id)
        if cursor is None:
            try:
                latest = fetch_latest_message_id(channel_id, config.discord_token)
            except TransientAPIError as error:
                logging.warning(
                    "Skipping initial PR review cursor check for channel %s due to transient Discord error: %s",
                    channel_id, error,
                )
                continue
            if latest:
                store.set_review_cursor(channel_id, latest)
            logging.info(
                "PR review is watching channel %s from message %s and will not backfill older links",
                channel_id, latest or "none",
            )
            continue
        try:
            messages = list(fetch_channel_messages(channel_id, config.discord_token, cursor))
        except TransientAPIError as error:
            logging.warning(
                "Skipping PR review poll for channel %s due to transient Discord error: %s",
                channel_id, error,
            )
            continue
        messages.sort(key=lambda item: int(item["id"]))
        for message in messages:
            try:
                handle_channel_message(config, store, channel_id, message)
            except Exception:
                logging.exception("PR review failed for message %s", message.get("id"))
            store.advance_review_cursor(channel_id, str(message["id"]))
