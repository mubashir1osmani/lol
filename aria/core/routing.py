"""Decide whether to answer, then pick a cheap or capable model with LiteLLM Autorouter.

Jev (TypeSafe System One) is one HTTP call. It is not a chat model. The custom
classifier only reads the tier that call already chose, so Jev is not called again.
"""

import hashlib
import inspect
import json
import logging
import os
import re
from dataclasses import dataclass

from aria.pr_review.reviews import asks_for_review, wants_recheck
from aria.engagement.poller import extract_pr_numbers_ordered

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_INPUT_USD_PER_TOKEN = 4.2e-8
FAST_MODEL = "anthropic/claude-haiku-4-5"
# Exact newest Claude Opus & Sonnet IDs verified in installed litellm.model_cost (provider: anthropic).
STRONG_REVIEW_MODEL = "anthropic/claude-opus-5-5"
FALLBACK_REVIEW_MODEL = "anthropic/claude-sonnet-5-5"
COMPLEX_DIFF_LINES = 250
COMPLEX_CHANGED_FILES = 6
COMPLEX_PR_COUNT = 2
_CRITICAL_PATH_TOKENS = (
    "litellm/proxy/",
    "litellm/router.py",
    "litellm/main.py",
    "litellm/utils.py",
    "litellm/litellm_core_utils/",
    "/auth",
    "auth_",
    "security",
    "spend",
)
_DECISION_CACHE: dict[str, "Decision"] = {}
_DAILY_COST = 0.0

ROUTING_CONFIG = {
    "classifier_type": "custom",
    "classifier_fallback": "heuristic",
    "tiers": {
        "SIMPLE": "fast",
        "MEDIUM": "fast",
        "COMPLEX": "capable",
        "REASONING": "capable",
    },
    "keyword_tier_rules": [
        {"keywords": ["stack trace", "traceback", "proxy config", "pull request", " pr "], "tier": "COMPLEX"},
    ],
    "session_affinity": True,
    "enable_context_window_escalation": True,
    "return_raw_model_name": True,
}


class TierClassifier:
    """Return the tier Jev already chose. A miss falls back to the heuristic."""

    async def classify(self, context):
        metadata = context.metadata or {}
        tier = metadata.get("decision_tier")
        return tier if isinstance(tier, str) and tier else None


@dataclass(frozen=True)
class Decision:
    reply: bool
    route: str
    tier: str
    reason: str
    model_id: str
    source: str
    input_tokens: int = 0
    cost_usd: float = 0.0
    should_reply_prob: float = 0.0
    route_confidence: float | None = None
    complexity_score: float = 0.0


VALID_ROUTES = frozenset({
    "pr_review",
    "support_question",
    "none",
    "simple_qa",
    "bug_report",
    "maintainer_only",
})
_SILENT_ROUTES = frozenset({"none", "maintainer_only"})


def obvious_skip(text: str) -> bool:
    body = (text or "").strip()
    if not body or len(body) < 8:
        return True
    letters = [ch for ch in body if ch.isalpha()]
    if len(letters) < 3:
        return True
    normalized = body.lower().rstrip(".!,~ ")
    if normalized in {"thanks", "thank you", "ty", "thx", "tysm", "lol", "lgtm", "ok", "okay", "nice", "gm", "got it", "will do", "sounds good"}:
        return True
    return False


def explicit_review(text: str, repository: str) -> bool:
    if wants_recheck(text or ""):
        return True
    numbers = extract_pr_numbers_ordered({"content": text or ""}, repository, allow_shorthand=True)
    return bool(numbers) and (asks_for_review(text or "") or True)


def _cache_key(channel: str, text: str) -> str:
    return hashlib.sha256(f"{channel}\n{text}".encode()).hexdigest()


def _questions() -> dict:
    return {
        "should_reply": {
            "type": "noul",
            "instructions": (
                "Is this Discord guild message a PR review request or a LiteLLM support "
                "question addressed to Aria (the bot), rather than chatter, a human-to-human "
                "discussion, a message mentioning another user, a maintainer telling a contributor "
                "to address/fix review issues (for example '@contributor please address these'), "
                "an announcement, or a maintainer-only decision?"
            ),
            "criteria": {
                "true": (
                    "A genuine PR review ask, re-check ask, or LiteLLM support/troubleshooting "
                    "question directly addressed to the bot or asking a question"
                ),
                "false": (
                    "Chit-chat, thanks, announcements, human-to-human discussion, messages "
                    "addressed to another user, maintainer instructions telling a contributor "
                    "to fix issues, or a maintainer-only decision"
                ),
            },
        },
        "route": {
            "type": "choice",
            "instructions": "Which route should handle this Discord message?",
            "criteria": {
                "pr_review": "A request to review, re-review, or check LiteLLM pull request(s) (not merely mentioning a PR or telling a contributor to fix review comments)",
                "support_question": "A LiteLLM usage, config, proxy, SDK, bug report, or troubleshooting question",
                "none": "Chit-chat, thanks, announcements, human-to-human discussion, messages addressed to another user, maintainer instructions to a contributor, or a maintainer-only call",
            },
        },
        "complexity": {
            "type": "score",
            "instructions": "How much reasoning does a good answer need?",
            "criteria": [
                "A short factual answer",
                "Some code or configuration detail",
                "Design, debugging, or a pull-request review",
            ],
        },
    }


def _tier(route: str, score: float) -> str:
    if score >= 1.5 or route in {"pr_review", "bug_report"}:
        return "REASONING" if score >= 1.5 and route == "bug_report" else "COMPLEX"
    if route in {"simple_qa", "support_question"}:
        return "SIMPLE" if score < 0.8 else "MEDIUM"
    return "MEDIUM"


def _from_jev(payload: dict, threshold: float) -> Decision:
    answers = payload.get("answers") or {}
    noul = (answers.get("should_reply") or {}).get("noul")
    route_ans = answers.get("route") or {}
    choice = route_ans.get("choice") or "none"
    raw_route_conf = route_ans.get("confidence")
    route_conf = float(raw_route_conf) if isinstance(raw_route_conf, (int, float)) else None
    score = (answers.get("complexity") or {}).get("score")
    score = float(score) if isinstance(score, (int, float)) else 0.0
    probability = float(noul) if isinstance(noul, (int, float)) else 0.0
    route = choice if choice in VALID_ROUTES else "none"
    reply = probability >= threshold and route not in _SILENT_ROUTES
    usage = payload.get("usage") or {}
    tokens = usage.get("input_tokens") if isinstance(usage.get("input_tokens"), int) else 0
    return Decision(
        reply=reply,
        route=route,
        tier=_tier(route, score),
        reason=f"should_reply={probability:.2f} route={route}",
        model_id=str(payload.get("model") or ""),
        source="jev",
        input_tokens=tokens,
        cost_usd=tokens * JEV_INPUT_USD_PER_TOKEN,
        should_reply_prob=probability,
        route_confidence=route_conf,
        complexity_score=score,
    )


def call_jev_questions(
    model: str,
    state: str,
    questions: dict,
    api_key: str,
    transport=None,
    *,
    timeout: float = 15.0,
) -> dict:
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode()
    if transport is not None:
        return transport(body)
    from urllib.request import Request
    from aria.core.api import _request_json
    return _request_json(
        Request(
            JEV_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "litellm-contributor-discord-bot",
            },
        ),
        attempts=1,
        timeout=timeout,
        max_retry_delay=0.0,
    )


def call_jev(model: str, state: str, api_key: str, transport=None) -> dict:
    return call_jev_questions(model, state, _questions(), api_key, transport=transport)


def decide(
    config,
    text: str,
    *,
    channel: str = "",
    context: str = "",
    transport=None,
    emit_span: bool = True,
    haiku_complete=None,
) -> Decision:
    """One Jev decision. Heuristics skip obvious chatter; Haiku JSON is fallback only."""
    if obvious_skip(text):
        return Decision(False, "skip", "SIMPLE", "obvious chatter", "", "heuristic")
    key = _cache_key(channel, text)
    cached = _DECISION_CACHE.get(key)
    if cached is not None:
        return cached
    state = json.dumps({
        "channel": channel,
        "context": (context or "")[:1000],
        "message": (text or "")[:1500],
    })
    from contextlib import nullcontext
    from aria.core.tracing import OPENINFERENCE_SPAN_KIND_CHAIN, child_span, current_agent_name

    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip() or getattr(config, "typesafe_api_key", None)
    model = getattr(config, "review_decision_model", None) or "jev-latest"
    threshold = float(getattr(config, "decision_reply_threshold", 0.7) or 0.7)
    span_cm = (
        child_span(
            "route_message",
            kind=OPENINFERENCE_SPAN_KIND_CHAIN,
            input_value={"channel": channel, "message": (text or "")[:800]},
            attributes={"discord.channel": str(channel)},
        )
        if emit_span and current_agent_name() is not None
        else nullcontext()
    )
    with span_cm as span:
        if api_key or transport is not None:
            try:
                payload = call_jev(model, state, api_key or "", transport)
                decision = _from_jev(payload, threshold)
            except Exception as error:
                logging.warning("Jev decision failed, using the Haiku fallback: %s", error)
                decision = _haiku_decision(config, text, complete=haiku_complete, context=context, threshold=threshold)
        else:
            decision = _haiku_decision(config, text, complete=haiku_complete, context=context, threshold=threshold)
        if span is not None:
            span.set_output({
                "reply": decision.reply,
                "route": decision.route,
                "tier": decision.tier,
                "source": decision.source,
                "reason": decision.reason,
                "should_reply_prob": decision.should_reply_prob,
                "complexity_score": decision.complexity_score,
            })
    logging.info(
        "Decision should_reply=%s route=%s model=%s source=%s cost_usd=%.8f",
        decision.reply, decision.route, decision.model_id or model, decision.source, decision.cost_usd,
    )
    _note_cost(decision.cost_usd)
    if len(_DECISION_CACHE) > 500:
        _DECISION_CACHE.clear()
    _DECISION_CACHE[key] = decision
    return decision


def _haiku_decision(
    config,
    text: str,
    complete=None,
    *,
    context: str = "",
    threshold: float = 0.7,
) -> Decision:
    model = config.review_classifier_model or FAST_MODEL
    user_content = (text or "")[:800]
    if context:
        user_content = f"Context:\n{context[:700]}\n\nMessage:\n{user_content}"
    if complete is None:
        import importlib.util
        import sys
        from aria.pr_review import review_llm as _review_llm

        if (
            getattr(_review_llm.complete_litellm, "__module__", "") == _review_llm.__name__
            and "litellm" not in sys.modules
            and importlib.util.find_spec("litellm") is None
        ):
            return Decision(False, "none", "COMPLEX", "classifier unavailable", "", "haiku")
        try:
            from contextlib import nullcontext
            from aria.core.tracing import (
                AGENT_ROUTER,
                agent_span,
                build_trace_metadata,
                current_agent_name,
                make_run_session_id,
            )

            active_agent = current_agent_name()
            trace_agent_cm = (
                agent_span(
                    AGENT_ROUTER,
                    session_id=make_run_session_id(AGENT_ROUTER, "haiku"),
                    input_value=user_content[:500],
                    attributes={"router.source": "haiku", "router.model": model},
                )
                if active_agent is None
                else nullcontext()
            )
            with trace_agent_cm as span:
                raw = _review_llm.complete_litellm(
                    model,
                    [
                        {
                            "role": "system",
                            "content": (
                                'Reply with JSON only: {"reply": true|false, '
                                '"route": "pr_review|support_question|none", '
                                '"confidence": 0.0, "reason": "short"}. '
                                "Set reply=false and route=none for human-to-human messages, messages "
                                "mentioning another non-bot user (and not Aria), or maintainer instructions "
                                "telling a contributor to fix review issues (e.g. '@contributor please address these')."
                            ),
                        },
                        {"role": "user", "content": user_content},
                    ],
                    metadata=build_trace_metadata(active_agent or AGENT_ROUTER),
                )
                if span is not None:
                    span.set_output(raw[:500])
        except Exception as error:
            logging.warning("Haiku decision fallback failed: %s", error)
            return Decision(False, "none", "COMPLEX", "classifier unavailable", "", "haiku")
    else:
        raw = complete(user_content)
    try:
        parsed = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except (ValueError, AttributeError):
        parsed = {}
    raw_route = parsed.get("route")
    route = raw_route if raw_route in VALID_ROUTES else "none"
    raw_conf = parsed.get("confidence")
    confidence = float(raw_conf) if isinstance(raw_conf, (int, float)) else (1.0 if parsed.get("reply") else 0.0)
    confidence = max(0.0, min(1.0, confidence))
    reply = bool(parsed.get("reply")) and route not in _SILENT_ROUTES and confidence >= threshold
    return Decision(
        reply,
        route,
        _tier(route, 0.0),
        str(parsed.get("reason") or "haiku"),
        model,
        "haiku",
        should_reply_prob=confidence,
        route_confidence=confidence,
    )


def _note_cost(amount: float) -> None:
    global _DAILY_COST
    if amount <= 0:
        return
    _DAILY_COST += amount
    logging.info("Decision cost today: $%.6f", _DAILY_COST)


def reset_decision_cache() -> None:
    global _DAILY_COST
    _DECISION_CACHE.clear()
    _DAILY_COST = 0.0


def routing_config(plugin=None) -> dict:
    config = dict(ROUTING_CONFIG)
    config["classifier_plugin"] = plugin or TierClassifier()
    return config


def build_router(config):
    """The documented Autorouter. ``fast`` is Haiku. ``capable`` is REVIEW_MODEL."""
    import litellm
    from aria.core.tracing import configure_litellm_tracing
    configure_litellm_tracing()
    capable = config.review_model or FALLBACK_REVIEW_MODEL
    fast = getattr(config, "fast_model", None) or FAST_MODEL
    return litellm.Router(
        model_list=[
            {"model_name": "fast", "litellm_params": {"model": fast}},
            {"model_name": "capable", "litellm_params": {"model": capable}},
            {"model_name": "auto", "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_config": routing_config(),
                "complexity_router_default_model": "capable",
            }},
        ],
        num_retries=0,
    )


@dataclass(frozen=True)
class ModelRoute:
    task: str
    primary: str
    fallback: str | None
    tier: str
    reason: str
    escalated: bool = False


def _is_anthropic_model(model: str) -> bool:
    low = (model or "").strip().lower()
    return low.startswith(("anthropic/", "claude-"))


def is_always_thinking_model(model: str | None) -> bool:
    """Return True for models (such as Claude 5.5) where thinking is always on."""
    low = (model or "").strip().lower()
    return "claude-opus-5" in low or "claude-sonnet-5" in low


def supports_custom_temperature(model: str) -> bool:
    """Return False for models (such as Claude 5.5) that only support temperature=1."""
    return not is_always_thinking_model(model)


def is_complex_pr(
    *,
    diff_lines: int = 0,
    changed_files: int = 0,
    pr_count: int = 1,
    file_paths: tuple[str, ...] | list[str] = (),
) -> tuple[bool, str]:
    """Return ``(is_complex, reason)`` for auto-escalation to the strong model."""
    reasons: list[str] = []
    if int(diff_lines or 0) >= COMPLEX_DIFF_LINES:
        reasons.append(f"diff_lines={int(diff_lines)}")
    if int(changed_files or 0) >= COMPLEX_CHANGED_FILES:
        reasons.append(f"changed_files={int(changed_files)}")
    if int(pr_count or 1) >= COMPLEX_PR_COUNT:
        reasons.append(f"pr_count={int(pr_count)}")
    for raw_path in file_paths or ():
        path = str(raw_path or "").strip().lower()
        if any(token in path for token in _CRITICAL_PATH_TOKENS):
            reasons.append("critical_path")
            break
    return (bool(reasons), ",".join(reasons))


# Review-capable model families across providers (primary or cross-provider fallback).
# Small/fast models (haiku, *-mini, flash, nano, lite, ...) are never eligible.
REVIEW_CAPABLE_MODEL_FAMILIES = (
    "claude-opus-",
    "claude-sonnet-",
    "gpt-5",
    "gpt-4.1",
    "gpt-4o",
    "o3",
    "o4",
    "gemini-2.5-pro",
    "gemini-3-pro",
    "gemini-3.1-pro",
)
REVIEW_CAPABLE_MODELS = (STRONG_REVIEW_MODEL, FALLBACK_REVIEW_MODEL)
_WEAK_REVIEW_MODEL_TOKENS = ("haiku", "mini", "nano", "flash", "lite", "small", "instant")
_WEAK_REVIEW_MODEL_RE = re.compile(
    r"(?:^|[-_.])(?:" + "|".join(_WEAK_REVIEW_MODEL_TOKENS) + r")(?:$|[-_.])"
)

_PROVIDER_ERROR_NAMES = frozenset({
    "AuthenticationError",
    "PermissionDeniedError",
    "RateLimitError",
    "ServiceUnavailableError",
    "InternalServerError",
    "APIConnectionError",
    "APITimeoutError",
    "BadGatewayError",
    "APIStatusError",
    "APIError",
    "NotFoundError",
    "BudgetExceededError",
    "OverloadedError",
})

_PROVIDER_ERROR_PATTERNS = (
    "credit balance",
    "insufficient_quota",
    "insufficient quota",
    "quota exceeded",
    "billing",
    "payment required",
    "invalid api key",
    "invalid_api_key",
    "authentication",
    "unauthorized",
    "permission denied",
    "rate limit",
    "rate_limit",
    "too many requests",
    "overloaded",
    "service unavailable",
    "internal server error",
    "bad gateway",
    "gateway timeout",
    "not_found_error",
    "model_not_found",
)

_PROVIDER_ERROR_STATUS_CODES = frozenset({401, 402, 403, 404, 429, 500, 502, 503, 504, 529})


_ROUTING_SECRET_RE = re.compile(
    r"(?i)(?:sk-[A-Za-z0-9_\-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}|Bearer\s+[A-Za-z0-9._\-]{10,}"
    r"|(?:api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?[^\s'\",;]{6,})"
)


def _redact_error_text(text: str) -> str:
    return _ROUTING_SECRET_RE.sub("[redacted]", str(text or ""))


def is_provider_error(error: BaseException) -> bool:
    """True when ``error`` is a provider-side failure eligible for fallback model retry."""
    name = type(error).__name__
    if name in _PROVIDER_ERROR_NAMES:
        return True
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int) and status_code in _PROVIDER_ERROR_STATUS_CODES:
        return True
    resp = getattr(error, "response", None)
    resp_status = getattr(resp, "status_code", None) if resp is not None else None
    if isinstance(resp_status, int) and resp_status in _PROVIDER_ERROR_STATUS_CODES:
        return True
    low = str(error or "").lower()
    if any(pat in low for pat in _PROVIDER_ERROR_PATTERNS):
        return True
    return any(f" {code}" in low or f"({code})" in low or f"status {code}" in low for code in (401, 402, 403, 429, 500, 502, 503, 504, 529))


def is_review_capable_model(model: str | None) -> bool:
    """True only for flagship review-capable models (never haiku/mini/flash/nano)."""
    low = (model or "").strip().lower()
    if not low:
        return False
    if low in {m.lower() for m in REVIEW_CAPABLE_MODELS}:
        return True
    base = low.rpartition("/")[2]
    if _WEAK_REVIEW_MODEL_RE.search(base):
        return False
    return base.startswith(REVIEW_CAPABLE_MODEL_FAMILIES)


def _capable_or(model: str, default: str, name: str) -> str:
    value = (model or "").strip()
    if not value:
        return default
    if is_review_capable_model(value):
        return value
    logging.warning("%s=%s is not review-capable; using %s", name, value, default)
    return default


def select_review_model(
    config,
    task: str = "review",
    *,
    diff_lines: int = 0,
    changed_files: int = 0,
    pr_count: int = 1,
    file_paths: tuple[str, ...] | list[str] = (),
) -> ModelRoute:
    """Model route for ``pr_review_agent``.

    - ``intent`` / ``classify``: message triage before any review exists (fast model).
    - Every review step (``plan``, ``substep``, ``triage``, ``summarize``, ``review``,
      ``followup``, ``compose``) routes only within the review-capable set:
      primary ``anthropic/claude-opus-5-5`` (``REVIEW_STRONG_MODEL``), fallback
      ``anthropic/claude-sonnet-5-5`` (``REVIEW_FALLBACK_MODEL``) on error. Configured
      models outside that set are ignored. Budget pressure forces an early
      ``submit_verdict`` on the same model instead of switching to a weaker one.
    """
    normalized_task = (task or "review").strip().lower()
    if normalized_task in {"intent", "classify"}:
        fast = (
            getattr(config, "review_classifier_model", None)
            or getattr(config, "fast_model", None)
            or FAST_MODEL
        )
        return ModelRoute(
            task=normalized_task,
            primary=fast,
            fallback=None,
            tier="fast",
            reason="intent_classification",
            escalated=False,
        )

    strong = _capable_or(getattr(config, "review_strong_model", None) or "", STRONG_REVIEW_MODEL, "REVIEW_STRONG_MODEL")
    configured_review = (getattr(config, "review_model", None) or "").strip()
    fallback_source = (getattr(config, "review_fallback_model", None) or "").strip()
    if not fallback_source and configured_review and configured_review != strong and is_review_capable_model(configured_review):
        fallback_source = configured_review
    fallback: str | None = _capable_or(fallback_source, FALLBACK_REVIEW_MODEL, "REVIEW_FALLBACK_MODEL")
    if fallback == strong:
        fallback = FALLBACK_REVIEW_MODEL if strong != FALLBACK_REVIEW_MODEL else None

    if normalized_task in {"plan", "substep", "summarize", "triage", "followup"}:
        return ModelRoute(
            task=normalized_task,
            primary=strong,
            fallback=fallback,
            tier="strong",
            reason="review_step_capable_only",
            escalated=False,
        )
    if normalized_task == "compose":
        multi = int(pr_count or 1) >= COMPLEX_PR_COUNT
        return ModelRoute(
            task="compose",
            primary=strong,
            fallback=fallback,
            tier="strong",
            reason="multi_pr_compose" if multi else "compose_default",
            escalated=multi,
        )
    complex_flag, complex_reason = is_complex_pr(
        diff_lines=diff_lines,
        changed_files=changed_files,
        pr_count=pr_count,
        file_paths=file_paths,
    )
    return ModelRoute(
        task="review",
        primary=strong,
        fallback=fallback,
        tier="strong",
        reason=f"escalated:{complex_reason}" if complex_flag else "review_default",
        escalated=complex_flag,
    )


def _caller_accepts_kwarg(caller, name: str) -> bool:
    try:
        sig = inspect.signature(caller)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())


def complete_with_fallback(
    config,
    route: ModelRoute,
    messages: list[dict],
    *,
    metadata: dict | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1600,
    complete_fn=None,
    meta_out: dict | None = None,
) -> tuple[str, str, bool]:
    """Execute one completion on ``route.primary`` and automatically fall back to ``route.fallback`` on error."""
    from aria.pr_review.review_llm import complete_litellm

    caller = complete_fn or complete_litellm
    extra_kwargs: dict = {}
    if meta_out is not None and (caller is complete_litellm or _caller_accepts_kwarg(caller, "meta_out")):
        extra_kwargs["meta_out"] = meta_out
    try:
        text = caller(
            route.primary,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
            **extra_kwargs,
        )
        return text, route.primary, False
    except Exception as primary_error:
        if not route.fallback or route.fallback == route.primary:
            raise
        logging.warning(
            "Autorouter primary model %s failed for %s (%s: %s, provider_error=%s); falling back to %s",
            route.primary,
            route.task,
            type(primary_error).__name__,
            _redact_error_text(str(primary_error))[:240],
            is_provider_error(primary_error),
            route.fallback,
        )
        if meta_out is not None:
            meta_out.clear()
        text = caller(
            route.fallback,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
            **extra_kwargs,
        )
        logging.info("Autorouter completed %s on fallback model=%s", route.task, route.fallback)
        return text, route.fallback, True


def capable_model(config) -> str:
    """The primary capable model for PR reviews (defaults to Opus 5.5)."""
    return select_review_model(config, "review").primary


def complete_auto(config, messages: list, *, session_id: str, tier: str, agent: str = "auto_router") -> str:
    """One Autorouter completion. The classifier reads ``tier`` and does not call Jev."""
    from aria.core.async_loop import run_coro_sync
    from aria.core.tracing import attach_litellm_parent_span, build_trace_metadata
    router = build_router(config)
    metadata = build_trace_metadata(agent, session_id=str(session_id), extra={"decision_tier": tier})
    metadata["decision_tier"] = tier
    call_kwargs: dict[str, object] = {
        "model": "auto",
        "messages": messages,
        "metadata": metadata,
    }
    attach_litellm_parent_span(call_kwargs, metadata=metadata)

    async def call():
        return await router.acompletion(**call_kwargs)

    response = run_coro_sync(call())
    selected = getattr(response, "model", "") or tier
    log_completion_cost(response, str(selected))
    choice = response.choices[0].message
    return getattr(choice, "content", "") or ""


def log_completion_cost(response, selected: str) -> float:
    try:
        import litellm
        cost = float(litellm.completion_cost(completion_response=response))
    except Exception:
        cost = 0.0
    logging.info("Reply model=%s cost_usd=%.6f", selected, cost)
    _note_cost(cost)
    return cost
