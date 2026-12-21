"""Single Discord message router for the three-agent Aria architecture.

Uses TypeSafe Jev (``POST https://api.typesafe.ai/v1/systemone``, model
``REVIEW_DECISION_MODEL`` default ``jev-latest``, ``TYPESAFE_API_KEY``) via
``aria.core.routing.decide`` as the single decision model:
1. Cheap prefilters (bots/webhooks, DMs, empty, already-handled message IDs,
   disallowed channels, obvious chatter) exit immediately with zero network
   calls and zero spans.
2. One TypeSafe Jev call classifies each message into ``pr_review``,
   ``support_question``, or ``none`` (with ``should_reply`` probability vs
   ``DECISION_REPLY_THRESHOLD``, route choice/confidence, and complexity score
   -> autorouter tier). That exact decision drives dispatch AND is reused for
   the downstream autorouter tier without a second Jev call.
3. The existing Haiku JSON call in ``aria.core.routing`` runs ONLY as a
   fallback when ``TYPESAFE_API_KEY`` is missing or Jev errors (with a final
   conservative heuristic fallback if Haiku is also unavailable).

Tracing invariant:
- When routing to ``pr_review_agent`` or ``support_agent``, the target agent
  opens its top-level ``litellm.trace_agent(...)`` span (``aria-pr-review`` or
  ``aria-support``) and records ``route_message`` as a ``CHAIN`` child span
  with the Jev decision and ``source=jev|fallback``.
- When the router decides ``none`` (or below threshold), a lightweight sampled
  ``aria-router`` agent trace (with a ``route_message`` ``CHAIN`` child span)
  is emitted so Lens stays observable without flooding. Prefilter drops emit
  zero spans.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import deque
from dataclasses import dataclass

from aria.core.config import Config, is_discord_id
from aria.engagement.poller import extract_pr_numbers, extract_pr_numbers_ordered
from aria.pr_review.pr_link import (
    extract_pr_numbers_for_link,
    handle_pr_link_request,
    is_pr_link_request,
)
from aria.pr_review.release_watch import (
    extract_watch_pr_numbers,
    handle_release_watch_request,
    is_release_watch_request,
)
from aria.pr_review.review_agent import redact
from aria.pr_review.reviews import (
    asks_for_review,
    discord_safe,
    mentions_bot_in_text,
    mentions_other_non_bot_user,
    thread_message_skip_reason,
    wants_recheck,
)
from aria.core.routing import (
    Decision,
    decide,
    explicit_review,
    obvious_skip,
    reset_decision_cache,
)
from aria.core.store import Store
from aria.support.support_agent import (
    LiteLLMKnowledgeBase,
    handle_routed_message as handle_support,
    is_dm_message,
    is_reply_to_other_human,
    is_support_channel_allowed,
    is_support_question,
)
from aria.core.tracing import (
    AGENT_PR_REVIEW,
    AGENT_ROUTER,
    AGENT_SUPPORT,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    agent_span,
    child_span,
    discord_source_url,
    make_run_session_id,
)

ROUTE_PR_REVIEW = AGENT_PR_REVIEW
ROUTE_SUPPORT = AGENT_SUPPORT
ROUTE_PR_LINK = "aria-pr-link"
ROUTE_RELEASE_WATCH = "aria-release-watch"
ROUTE_NONE = "none"

ROUTER_CONFIDENCE_THRESHOLD = 0.70
NONE_ROUTE_TRACE_SAMPLE_RATE = 0.10

_THREAD_CHANNEL_TYPES = frozenset({10, 11, 12})
_MAX_RECENT_CHANNELS = 500
_MAX_RECENT_PER_CHANNEL = 6
_DEFAULT_RECENT_CONTEXT_LIMIT = 5

_RECENT_MESSAGES_LOCK = threading.Lock()
_RECENT_CHANNEL_MESSAGES: dict[str, deque[dict[str, object]]] = {}


@dataclass(frozen=True)
class RouteDecision:
    target: str  # "aria-pr-review" | "aria-support" | "none"
    reason: str
    pr_numbers: tuple[int, ...] = ()
    asking_for_review: bool = False
    should_reply: bool = False
    confidence: float | None = None
    route_confidence: float | None = None
    complexity_score: float = 0.0
    intent: str = "none"
    jev_route: str = "none"
    tier: str = "SIMPLE"
    source: str = "jev"  # "jev" | "fallback" | "prefilter"
    fallback_detail: str | None = None
    model: str | None = None
    input_tokens: int = 0
    cost_usd: float = 0.0
    router_input: dict[str, object] | None = None

    def to_trace_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "target": self.target,
            "intent": self.intent,
            "jev_route": self.jev_route,
            "should_reply": self.should_reply,
            "reason": self.reason,
            "pr_numbers": list(self.pr_numbers),
            "asking_for_review": self.asking_for_review,
            "confidence": self.confidence,
            "route_confidence": self.route_confidence,
            "complexity_score": self.complexity_score,
            "tier": self.tier,
            "decision_tier": self.tier,
            "source": self.source,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "cost_usd": self.cost_usd,
        }
        if self.fallback_detail:
            payload["fallback_detail"] = self.fallback_detail
        if self.router_input is not None:
            payload["router_input"] = dict(self.router_input)
        return payload


def is_review_channel_allowed(config: Config, channel_id: str) -> bool:
    """True when ``pr_review_agent`` is enabled and watches ``channel_id``."""
    if not getattr(config, "pr_review_enabled", False):
        return False
    return bool(config.review_watch_all_channels) or str(channel_id) in config.review_channel_ids


def record_channel_message(channel_id: str, message: dict) -> None:
    """Record a sanitized recent guild message in memory for router context."""
    cid = str(channel_id or "").strip()
    content = str(message.get("content") or "").strip()
    if not cid or not content:
        return
    msg_id = str(message.get("id") or "").strip()
    author = message.get("author") or {}
    author_name = (
        str(author.get("username") or author.get("name") or author.get("id") or "user").strip()
    )
    entry: dict[str, object] = {
        "id": msg_id,
        "author": discord_safe(author_name)[:60],
        "is_bot": bool(author.get("bot")),
        "content": redact(discord_safe(content))[:300],
    }
    with _RECENT_MESSAGES_LOCK:
        buf = _RECENT_CHANNEL_MESSAGES.get(cid)
        if buf is None:
            if len(_RECENT_CHANNEL_MESSAGES) >= _MAX_RECENT_CHANNELS:
                oldest = next(iter(_RECENT_CHANNEL_MESSAGES))
                _RECENT_CHANNEL_MESSAGES.pop(oldest, None)
            buf = deque(maxlen=_MAX_RECENT_PER_CHANNEL)
            _RECENT_CHANNEL_MESSAGES[cid] = buf
        if msg_id and any(item.get("id") == msg_id for item in buf):
            return
        buf.append(entry)


def recent_channel_messages(
    channel_id: str,
    *,
    exclude_message_id: str | None = None,
    limit: int = _DEFAULT_RECENT_CONTEXT_LIMIT,
) -> list[dict[str, object]]:
    """Return up to ``limit`` sanitized prior messages recorded for ``channel_id``."""
    cid = str(channel_id or "").strip()
    if not cid or limit <= 0:
        return []
    excluded = str(exclude_message_id or "").strip()
    with _RECENT_MESSAGES_LOCK:
        items = list(_RECENT_CHANNEL_MESSAGES.get(cid, ()))
    filtered = [
        {
            "author": item.get("author", "user"),
            "is_bot": bool(item.get("is_bot")),
            "content": item.get("content", ""),
        }
        for item in items
        if not excluded or item.get("id") != excluded
    ]
    return filtered[-limit:]


def reset_router_state() -> None:
    """Clear in-memory recent channel buffers and Jev decision cache (intended for tests)."""
    with _RECENT_MESSAGES_LOCK:
        _RECENT_CHANNEL_MESSAGES.clear()
    reset_decision_cache()


def _sanitize_recent_messages(
    raw_messages: object,
    *,
    limit: int = _DEFAULT_RECENT_CONTEXT_LIMIT,
) -> list[dict[str, object]]:
    if not isinstance(raw_messages, (list, tuple)):
        return []
    cleaned: list[dict[str, object]] = []
    for item in raw_messages[-limit:]:
        if isinstance(item, dict):
            author_obj = item.get("author")
            if isinstance(author_obj, dict):
                author_label = str(
                    author_obj.get("username") or author_obj.get("name") or author_obj.get("id") or "user"
                )
                is_bot = bool(author_obj.get("bot"))
            else:
                author_label = str(author_obj or "user")
                is_bot = bool(item.get("is_bot"))
            text = str(item.get("content") or item.get("text") or "").strip()
            if not text:
                continue
            cleaned.append(
                {
                    "author": discord_safe(author_label)[:60],
                    "is_bot": is_bot,
                    "content": redact(discord_safe(text))[:300],
                }
            )
        elif isinstance(item, str) and item.strip():
            cleaned.append(
                {
                    "author": "user",
                    "is_bot": False,
                    "content": redact(discord_safe(item.strip()))[:300],
                }
            )
    return cleaned[-limit:]


def _none_trace_sample_rate(override: float | None = None) -> float:
    if override is not None:
        raw: object = override
    else:
        raw = os.environ.get("ROUTER_NONE_TRACE_SAMPLE_RATE", NONE_ROUTE_TRACE_SAMPLE_RATE)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return NONE_ROUTE_TRACE_SAMPLE_RATE
    return max(0.0, min(1.0, value))


def _should_sample_none_trace(
    channel_id: str,
    message_id: str,
    text: str,
    sample_rate: float,
) -> bool:
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    key = f"{channel_id}:{message_id or text[:80]}".encode("utf-8", errors="ignore")
    bucket = int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big") / float(1 << 32)
    return bucket < sample_rate


def _is_thread_message(message: dict) -> bool:
    if message.get("is_thread") is True:
        return True
    if message.get("parent_id"):
        return True
    raw_type = message.get("channel_type")
    if isinstance(raw_type, int) and raw_type in _THREAD_CHANNEL_TYPES:
        return True
    return False


def _is_reply_message(message: dict) -> bool:
    if message.get("type") == 19:
        return True
    if isinstance(message.get("message_reference"), dict) and message["message_reference"].get("message_id"):
        return True
    if isinstance(message.get("referenced_message"), dict):
        return True
    return False


def _prefilter_message(
    config: Config,
    channel_id: str,
    message: dict,
    *,
    store: Store | None = None,
) -> RouteDecision | None:
    """Cheap deterministic prefilters that exit with zero network calls and zero spans."""
    author = message.get("author") or {}
    if author.get("bot") or message.get("webhook_id"):
        return RouteDecision(ROUTE_NONE, "bot_or_webhook", source="prefilter")

    if is_dm_message(message):
        return RouteDecision(ROUTE_NONE, "dm_channel", source="prefilter")

    text = str(message.get("content") or "")
    if not text.strip():
        return RouteDecision(ROUTE_NONE, "empty_message", source="prefilter")

    message_id = str(message.get("id") or "").strip()
    if store is not None and is_discord_id(message_id):
        try:
            if store.has_support_reply(message_id):
                return RouteDecision(ROUTE_NONE, "already_replied", source="prefilter")
        except Exception:
            logging.warning("Could not check support reply history for message %s", message_id)
        if hasattr(store, "has_done_review_message"):
            try:
                if store.has_done_review_message(message_id):
                    return RouteDecision(ROUTE_NONE, "already_handled", source="prefilter")
            except Exception:
                logging.warning("Could not check review request history for message %s", message_id)

    parent_id = str(message.get("parent_id") or "") or None
    review_allowed = is_review_channel_allowed(config, channel_id)
    support_allowed = is_support_channel_allowed(config, channel_id, parent_id=parent_id)
    if not review_allowed and not support_allowed:
        return RouteDecision(ROUTE_NONE, "channel_not_allowed", source="prefilter")

    if _is_thread_message(message):
        thread_skip = thread_message_skip_reason(config, message)
        if thread_skip:
            return RouteDecision(ROUTE_NONE, thread_skip, source="prefilter")

    if obvious_skip(text) and not (
        review_allowed
        and (
            wants_recheck(text)
            or extract_pr_numbers_ordered(message, config.github_repository, allow_shorthand=True)
        )
    ):
        return RouteDecision(ROUTE_NONE, "obvious_chatter", source="prefilter")

    return None


def _build_router_input(
    config: Config,
    channel_id: str,
    message: dict,
    *,
    recent_messages: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    text = str(message.get("content") or "")
    message_id = str(message.get("id") or "").strip()
    parent_id = str(message.get("parent_id") or "") or None
    if recent_messages is not None:
        context_messages = _sanitize_recent_messages(recent_messages)
    elif message.get("recent_messages") is not None:
        context_messages = _sanitize_recent_messages(message.get("recent_messages"))
    else:
        context_messages = recent_channel_messages(channel_id, exclude_message_id=message_id)

    review_allowed = is_review_channel_allowed(config, channel_id)
    pr_numbers = tuple(
        extract_pr_numbers_ordered(
            message,
            config.github_repository,
            allow_shorthand=review_allowed,
        )
    )
    return {
        "repository": config.github_repository,
        "channel_id": str(channel_id),
        "channel_name": discord_safe(str(message.get("channel_name") or ""))[:80],
        "is_thread": _is_thread_message(message),
        "is_reply": _is_reply_message(message),
        "reply_to_other_human": is_reply_to_other_human(message),
        "mentions_other_human": mentions_other_non_bot_user(config, message),
        "mentions_bot": mentions_bot_in_text(config, message),
        "review_channel_allowed": review_allowed,
        "support_channel_allowed": is_support_channel_allowed(config, channel_id, parent_id=parent_id),
        "pr_numbers": list(pr_numbers),
        "message_text": redact(discord_safe(text))[:1500],
        "recent_messages": context_messages,
    }


def _format_jev_context(router_input: dict[str, object]) -> str:
    context_obj = {
        "repository": router_input.get("repository", ""),
        "channel_name": router_input.get("channel_name", ""),
        "is_thread": bool(router_input.get("is_thread")),
        "is_reply": bool(router_input.get("is_reply")),
        "reply_to_other_human": bool(router_input.get("reply_to_other_human")),
        "mentions_other_human": bool(router_input.get("mentions_other_human")),
        "mentions_bot": bool(router_input.get("mentions_bot")),
        "review_channel_allowed": bool(router_input.get("review_channel_allowed")),
        "support_channel_allowed": bool(router_input.get("support_channel_allowed")),
        "pr_numbers": router_input.get("pr_numbers") or [],
        "recent_messages": router_input.get("recent_messages") or [],
    }
    return json.dumps(context_obj, ensure_ascii=False)


def _normalize_intent(jev_route: str) -> str:
    route = (jev_route or "").strip().lower()
    if route == "pr_review":
        return "pr_review"
    if route in {"support_question", "simple_qa", "bug_report"}:
        return "support_question"
    return "none"


def _classify_route_heuristic(
    config: Config,
    channel_id: str,
    message: dict,
    *,
    router_input: dict[str, object] | None = None,
) -> RouteDecision:
    """Conservative deterministic fallback used only when both Jev and Haiku fallback are unavailable."""
    text = str(message.get("content") or "")
    repo = config.github_repository
    url_pr_numbers = tuple(extract_pr_numbers(message, repo))

    if is_review_channel_allowed(config, channel_id):
        review_pr_numbers = tuple(extract_pr_numbers_ordered(message, repo, allow_shorthand=True))
        if review_pr_numbers or explicit_review(text, repo):
            return RouteDecision(
                ROUTE_PR_REVIEW,
                "explicit_pr_review",
                pr_numbers=review_pr_numbers,
                asking_for_review=True,
                should_reply=True,
                intent="pr_review",
                jev_route="pr_review",
                tier="COMPLEX",
                source="fallback",
                fallback_detail="heuristic",
                router_input=router_input,
            )
        if config.review_classify and (asks_for_review(text) or wants_recheck(text)):
            return RouteDecision(
                ROUTE_PR_REVIEW,
                "review_ask_without_link",
                pr_numbers=(),
                asking_for_review=True,
                should_reply=True,
                intent="pr_review",
                jev_route="pr_review",
                tier="COMPLEX",
                source="fallback",
                fallback_detail="heuristic",
                router_input=router_input,
            )

    if url_pr_numbers or asks_for_review(text) or wants_recheck(text):
        return RouteDecision(
            ROUTE_NONE,
            "pr_review_not_enabled_for_channel",
            pr_numbers=url_pr_numbers,
            intent="none",
            jev_route="none",
            source="fallback",
            fallback_detail="heuristic",
            router_input=router_input,
        )

    parent_id = str(message.get("parent_id") or "") or None
    if is_support_channel_allowed(config, channel_id, parent_id=parent_id):
        if is_reply_to_other_human(message):
            return RouteDecision(
                ROUTE_NONE,
                "reply_to_human",
                intent="none",
                jev_route="none",
                source="fallback",
                fallback_detail="heuristic",
                router_input=router_input,
            )
        if obvious_skip(text):
            return RouteDecision(
                ROUTE_NONE,
                "obvious_chatter",
                intent="none",
                jev_route="none",
                source="fallback",
                fallback_detail="heuristic",
                router_input=router_input,
            )
        if is_support_question(text, repo):
            return RouteDecision(
                ROUTE_SUPPORT,
                "support_question",
                pr_numbers=(),
                should_reply=True,
                intent="support_question",
                jev_route="support_question",
                tier="SIMPLE",
                source="fallback",
                fallback_detail="heuristic",
                router_input=router_input,
            )

    return RouteDecision(
        ROUTE_NONE,
        "unmatched",
        intent="none",
        jev_route="none",
        source="fallback",
        fallback_detail="heuristic",
        router_input=router_input,
    )


def _route_from_jev_decision(
    config: Config,
    message: dict,
    jev: Decision,
    *,
    router_input: dict[str, object],
) -> RouteDecision:
    intent = _normalize_intent(jev.route)
    source = "jev" if jev.source == "jev" else "fallback"
    fallback_detail = None if source == "jev" else jev.source
    url_pr_numbers = tuple(extract_pr_numbers(message, config.github_repository))
    review_allowed = bool(router_input["review_channel_allowed"])
    support_allowed = bool(router_input["support_channel_allowed"])
    pr_numbers = (
        tuple(extract_pr_numbers_ordered(message, config.github_repository, allow_shorthand=True))
        if review_allowed
        else url_pr_numbers
    )
    reason = redact(discord_safe(jev.reason or ""))[:200] or f"{source}_{intent}"

    common = dict(
        should_reply=jev.reply,
        confidence=jev.should_reply_prob,
        route_confidence=jev.route_confidence,
        complexity_score=jev.complexity_score,
        intent=intent,
        jev_route=jev.route,
        tier=jev.tier,
        source=source,
        fallback_detail=fallback_detail,
        model=jev.model_id or None,
        input_tokens=jev.input_tokens,
        cost_usd=jev.cost_usd,
        router_input=router_input,
    )

    if not jev.reply or intent == "none":
        threshold = float(getattr(config, "decision_reply_threshold", ROUTER_CONFIDENCE_THRESHOLD) or ROUTER_CONFIDENCE_THRESHOLD)
        if intent != "none" and jev.should_reply_prob < threshold:
            reason = f"below_confidence_threshold:{reason}"
        return RouteDecision(
            ROUTE_NONE,
            reason,
            pr_numbers=pr_numbers,
            asking_for_review=False,
            **common,
        )

    if intent == "pr_review":
        if not review_allowed:
            return RouteDecision(
                ROUTE_NONE,
                "pr_review_not_enabled_for_channel",
                pr_numbers=pr_numbers,
                asking_for_review=True,
                **common,
            )
        return RouteDecision(
            ROUTE_PR_REVIEW,
            reason,
            pr_numbers=pr_numbers,
            asking_for_review=True,
            **common,
        )

    # intent == "support_question"
    if not support_allowed:
        return RouteDecision(
            ROUTE_NONE,
            "support_not_enabled_for_channel",
            pr_numbers=pr_numbers,
            asking_for_review=False,
            **common,
        )
    if is_reply_to_other_human(message):
        return RouteDecision(
            ROUTE_NONE,
            "reply_to_human",
            pr_numbers=pr_numbers,
            asking_for_review=False,
            **common,
        )
    if url_pr_numbers:
        return RouteDecision(
            ROUTE_NONE,
            "pr_review_not_enabled_for_channel",
            pr_numbers=url_pr_numbers,
            asking_for_review=False,
            **common,
        )
    return RouteDecision(
        ROUTE_SUPPORT,
        reason,
        pr_numbers=(),
        asking_for_review=False,
        **common,
    )


def _emit_none_route_span(
    channel_id: str,
    message: dict,
    decision: RouteDecision,
    *,
    guild_id: str | None = None,
    sample_rate: float | None = None,
) -> bool:
    """Emit a lightweight sampled ``aria-router`` trace for Jev/Haiku ``none`` decisions."""
    if decision.source == "prefilter" or decision.fallback_detail == "heuristic":
        return False
    rate = _none_trace_sample_rate(sample_rate)
    message_id = str(message.get("id") or "")
    text = str(message.get("content") or "")
    if not _should_sample_none_trace(str(channel_id), message_id, text, rate):
        return False
    route_input = decision.router_input or {
        "channel_id": str(channel_id),
        "message_text": redact(discord_safe(text))[:500],
    }
    route_output = {k: v for k, v in decision.to_trace_dict().items() if k != "router_input"}
    route_attrs = {
        "router.target": ROUTE_NONE,
        "router.intent": decision.intent,
        "router.jev_route": decision.jev_route,
        "router.should_reply": decision.should_reply,
        "router.confidence": decision.confidence,
        "router.complexity_score": decision.complexity_score,
        "router.tier": decision.tier,
        "router.reason": decision.reason,
        "router.source": decision.source,
        "router.model": decision.model or "",
        "router.sampled": True,
    }
    author_id = str((message.get("author") or {}).get("id") or "").strip()
    source_url = discord_source_url(guild_id, channel_id, message_id) or None
    with agent_span(
        AGENT_ROUTER,
        session_id=make_run_session_id(AGENT_ROUTER, str(channel_id)),
        user_id=author_id or None,
        source_type="discord",
        source_url=source_url,
        source_title=redact(discord_safe(text))[:80] or None,
        input_value=route_input,
        attributes=route_attrs,
    ) as root_span:
        with child_span(
            "route_message",
            kind=OPENINFERENCE_SPAN_KIND_CHAIN,
            input_value=route_input,
            attributes=route_attrs,
        ) as span:
            span.set_output(route_output)
        root_span.set_output(route_output)
    return True


def _pr_link_route_decision(
    config: Config,
    message: dict,
    *,
    store: Store | None = None,
) -> RouteDecision | None:
    if not is_pr_link_request(config, message):
        return None
    message_id = str(message.get("id") or "").strip()
    if store is not None and is_discord_id(message_id):
        try:
            if store.has_support_reply(message_id):
                return RouteDecision(ROUTE_NONE, "already_replied", source="prefilter")
        except Exception:
            logging.warning("Could not check support reply history for message %s", message_id)
    numbers = tuple(extract_pr_numbers_for_link(message, config.github_repository))
    return RouteDecision(
        ROUTE_PR_LINK,
        "explicit_pr_link",
        pr_numbers=numbers,
        should_reply=True,
        intent="pr_link",
        jev_route="pr_link",
        tier="SIMPLE",
        source="prefilter",
    )


def _release_watch_route_decision(
    config: Config,
    message: dict,
    *,
    store: Store | None = None,
) -> RouteDecision | None:
    if not _is_thread_message(message):
        return None
    if not is_release_watch_request(config, message, in_review_thread=False):
        return None
    message_id = str(message.get("id") or "").strip()
    if store is not None and is_discord_id(message_id):
        try:
            if store.has_support_reply(message_id):
                return RouteDecision(ROUTE_NONE, "already_replied", source="prefilter")
        except Exception:
            logging.warning("Could not check support reply history for message %s", message_id)
    numbers = tuple(extract_watch_pr_numbers(message, config.github_repository))
    return RouteDecision(
        ROUTE_RELEASE_WATCH,
        "explicit_release_watch",
        pr_numbers=numbers,
        should_reply=True,
        intent="release_watch",
        jev_route="release_watch",
        tier="SIMPLE",
        source="prefilter",
    )


def classify_route(
    config: Config,
    channel_id: str,
    message: dict,
    *,
    store: Store | None = None,
    recent_messages: list[dict[str, object]] | None = None,
    jev_transport=None,
    haiku_complete=None,
) -> RouteDecision:
    """Classify a Discord guild message via a single TypeSafe Jev decision.

    Runs cheap prefilters first, then calls ``aria.core.routing.decide``
    (TypeSafe Jev when ``TYPESAFE_API_KEY`` is configured, falling back to the
    existing Haiku JSON decision only when the key is missing or Jev errors, and
    to conservative heuristics if both are unavailable).
    """
    pr_link_decision = _pr_link_route_decision(config, message, store=store)
    if pr_link_decision is not None:
        return pr_link_decision

    watch_decision = _release_watch_route_decision(config, message, store=store)
    if watch_decision is not None:
        return watch_decision

    prefiltered = _prefilter_message(config, str(channel_id), message, store=store)
    if prefiltered is not None:
        return prefiltered

    router_input = _build_router_input(
        config,
        str(channel_id),
        message,
        recent_messages=recent_messages,
    )
    channel_label = str(router_input.get("channel_name") or channel_id)
    jev_context = _format_jev_context(router_input)
    safe_text = str(router_input.get("message_text") or "")

    jev_decision = decide(
        config,
        safe_text,
        channel=channel_label,
        context=jev_context,
        transport=jev_transport,
        emit_span=False,
        haiku_complete=haiku_complete,
    )

    if jev_decision.source == "haiku" and jev_decision.reason == "classifier unavailable":
        return _classify_route_heuristic(
            config,
            str(channel_id),
            message,
            router_input=router_input,
        )

    return _route_from_jev_decision(
        config,
        message,
        jev_decision,
        router_input=router_input,
    )


def route_and_dispatch_message(
    config: Config,
    store: Store | None,
    channel_id: str,
    message: dict,
    *,
    kb: LiteLLMKnowledgeBase | None = None,
    support_complete=None,
    support_responses_fn=None,
    support_poster=None,
    recent_messages: list[dict[str, object]] | None = None,
    jev_transport=None,
    haiku_complete=None,
    none_trace_sample_rate: float | None = None,
) -> RouteDecision:
    """Route one Discord guild message using the single Jev decision and dispatch to the agent.

    Advances the review cursor on watched review channels before routing.
    Reuses the Jev decision tier in ``route_info`` (no second Jev call).
    When routed to an agent, passes ``route_info`` so ``route_message`` is
    emitted as a ``CHAIN`` span parented to the target agent's root span.
    When routed to ``none`` by Jev/Haiku, emits a lightweight sampled ``CHAIN``
    root span ``route_message``.
    """
    message_id = str(message.get("id") or "")
    if (
        store is not None
        and getattr(config, "pr_review_enabled", False)
        and str(channel_id) in config.review_channel_ids
        and is_discord_id(message_id)
    ):
        try:
            store.advance_review_cursor(str(channel_id), message_id)
        except Exception:
            logging.warning("Could not advance review cursor for channel %s", channel_id)

    pr_link_decision = _pr_link_route_decision(config, message, store=store)
    if pr_link_decision is not None:
        if pr_link_decision.target == ROUTE_PR_LINK:
            msg_with_channel = dict(message)
            msg_with_channel.setdefault("channel_id", str(channel_id))
            handle_pr_link_request(
                config,
                store,
                msg_with_channel,
                message_poster=support_poster,
            )
        return pr_link_decision

    watch_decision = _release_watch_route_decision(config, message, store=store)
    if watch_decision is not None:
        if watch_decision.target == ROUTE_RELEASE_WATCH:
            msg_with_channel = dict(message)
            msg_with_channel.setdefault("channel_id", str(channel_id))
            handle_release_watch_request(
                config,
                store,
                msg_with_channel,
                message_poster=support_poster,
            )
        return watch_decision

    in_thread = _is_thread_message(message)
    parent_id = str(message.get("parent_id") or "") or None
    thread_review_allowed = in_thread and (
        is_review_channel_allowed(config, str(channel_id))
        or (parent_id is not None and is_review_channel_allowed(config, parent_id))
    )
    if (
        thread_review_allowed
        and store is not None
        and _prefilter_message(config, str(channel_id), message, store=store) is None
    ):
        from aria.pr_review.review_job import handle_thread_review_request, is_thread_review_request

        if is_thread_review_request(config, message):
            action = handle_thread_review_request(config, store, message)
            logging.info("Thread %s review request handled in-thread (%s)", channel_id, action)
            return RouteDecision(ROUTE_PR_REVIEW, f"thread_review_request:{action}", source="prefilter")

    decision = classify_route(
        config,
        str(channel_id),
        message,
        store=store,
        recent_messages=recent_messages,
        jev_transport=jev_transport,
        haiku_complete=haiku_complete,
    )
    if decision.target == ROUTE_PR_REVIEW:
        if store is None:
            logging.warning("PR review message routed without a Store; skipping")
            return RouteDecision(ROUTE_NONE, "missing_store", source=decision.source)
        if in_thread:
            # Never open a review thread from inside a thread: review in this thread or ask for the PR link.
            from aria.pr_review.review_job import handle_thread_review_request

            action = handle_thread_review_request(config, store, message)
            logging.info("Thread %s review request handled in-thread (%s)", channel_id, action)
            return decision
        from aria.pr_review.pr_review_agent import handle_routed_message as handle_pr_review

        handle_pr_review(
            config,
            store,
            str(channel_id),
            message,
            route_info=decision.to_trace_dict(),
        )
        return decision

    if decision.target == ROUTE_SUPPORT:
        if store is not None and is_discord_id(message_id) and store.has_support_reply(message_id):
            return RouteDecision(ROUTE_NONE, "already_replied", source="prefilter")
        handle_support(
            config,
            store,
            str(channel_id),
            message,
            kb=kb,
            complete=support_complete,
            responses_fn=support_responses_fn,
            poster=support_poster,
            route_info=decision.to_trace_dict(),
        )
        return decision

    _emit_none_route_span(
        str(channel_id),
        message,
        decision,
        guild_id=getattr(config, "discord_guild_id", None),
        sample_rate=none_trace_sample_rate,
    )
    return decision


__all__ = [
    "NONE_ROUTE_TRACE_SAMPLE_RATE",
    "ROUTE_NONE",
    "ROUTE_PR_LINK",
    "ROUTE_PR_REVIEW",
    "ROUTE_RELEASE_WATCH",
    "ROUTE_SUPPORT",
    "ROUTER_CONFIDENCE_THRESHOLD",
    "RouteDecision",
    "classify_route",
    "is_review_channel_allowed",
    "recent_channel_messages",
    "record_channel_message",
    "reset_router_state",
    "route_and_dispatch_message",
]
