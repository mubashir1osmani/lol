"""LiteLLM written review. Imported only when a review actually runs.

The SDK is imported inside the call so the Friday roundup and contributor
roles keep working when the package is not installed.
"""

import contextvars
import json
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass, field

from aria.pr_review.reviews import (
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    format_finding_bullet,
    load_review_standards,
    normalize_verdict,
)
from aria.core.tracing import (
    AGENT_PR_REVIEW,
    attach_litellm_parent_span,
    build_trace_metadata,
    configure_litellm_tracing,
    current_agent_name,
    normalize_model_name,
    tool_span,
)

DIFF_CHUNK_CHARS = 20_000
DIFF_MAX_CHUNKS = 3
ANTHROPIC_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}
MAX_ANTHROPIC_CACHE_BREAKPOINTS = 4
DEFAULT_REVIEW_MAX_COST_USD = 1.0
DEFAULT_COST_DEGRADE_RATIO = 0.60

# USD per 1M tokens: (input, output, cache_read, cache_creation).
_MODEL_PRICING_PER_MTOK: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("claude-opus-4-1", (15.0, 75.0, 1.50, 18.75)),
    ("claude-opus-4-0", (15.0, 75.0, 1.50, 18.75)),
    ("claude-opus-5", (5.0, 25.0, 0.50, 6.25)),
    ("claude-opus-4-6", (5.0, 25.0, 0.50, 6.25)),
    ("claude-opus-4-5", (5.0, 25.0, 0.50, 6.25)),
    ("claude-opus", (5.0, 25.0, 0.50, 6.25)),
    ("claude-sonnet", (3.0, 15.0, 0.30, 3.75)),
    ("claude-haiku", (1.0, 5.0, 0.10, 1.25)),
    ("gpt-4o-mini", (0.15, 0.60, 0.075, 0.15)),
    ("gpt-4o", (2.50, 10.0, 1.25, 2.50)),
    ("gpt-5", (2.00, 8.0, 0.20, 2.00)),
)

# Official Render Sandboxes upper-bound hourly USD rates:
# active CPU ($0.12 / vCPU-hr) + provisioned RAM ($0.019 / GB-hr).
SANDBOX_PLAN_HOURLY_USD: dict[str, float] = {
    "1c-2g": 0.158,
    "2c-4g": 0.316,
    "4c-8g": 0.632,
    "8c-16g": 1.264,
}


def estimate_sandbox_cost_usd(plan: str | None, duration_seconds: float) -> float:
    """Estimate USD cost for one Render Sandbox run given compute plan and wall-clock seconds."""
    secs = max(0.0, float(duration_seconds or 0.0))
    rate = SANDBOX_PLAN_HOURLY_USD.get(str(plan or "4c-8g").strip().lower(), SANDBOX_PLAN_HOURLY_USD["4c-8g"])
    return round((secs / 3600.0) * rate, 6)


def is_anthropic_model(model: str | None) -> bool:
    """Return True when ``model`` routes to Anthropic Claude."""
    low = normalize_model_name(model).lower()
    return low.startswith(("anthropic/", "claude-"))


def anthropic_cache_injection_points(model: str | None) -> list[dict[str, object]] | None:
    """Return LiteLLM ``cache_control_injection_points`` for Anthropic models, else ``None``."""
    if not is_anthropic_model(model):
        return None
    return [
        # tools + system prompt
        {"location": "message", "role": "system"},
        # first user prompt (task + prefetched diffs/CI): LiteLLM targets ``index`` before
        # ``role``, so the old ``role=user, index=0`` hit the system message again.
        {"location": "message", "index": 1},
        # rolling breakpoint on the newest message
        {"location": "message", "index": -1},
    ]


def _strip_cache_control_from_content(content: object) -> object:
    if not isinstance(content, list):
        return content
    cleaned: list[object] = []
    for block in content:
        if isinstance(block, dict):
            copied = {k: v for k, v in block.items() if k != "cache_control"}
            cleaned.append(copied)
        else:
            cleaned.append(block)
    return cleaned


def _mark_message_cacheable(message: dict) -> dict:
    """Return a copy of ``message`` with Anthropic ``cache_control`` on its final text block."""
    copied = dict(message)
    content = copied.get("content")
    if isinstance(content, str):
        if content.strip():
            copied["content"] = [
                {"type": "text", "text": content, "cache_control": dict(ANTHROPIC_CACHE_CONTROL)}
            ]
        return copied
    if isinstance(content, list) and content:
        blocks: list[object] = [dict(b) if isinstance(b, dict) else b for b in content]
        for idx in range(len(blocks) - 1, -1, -1):
            block = blocks[idx]
            if isinstance(block, dict) and (block.get("text") or block.get("content") or block.get("type")):
                block["cache_control"] = dict(ANTHROPIC_CACHE_CONTROL)
                copied["content"] = blocks
                return copied
    return copied


def inject_anthropic_cache_control(
    messages: list[dict],
    model: str | None,
    *,
    cache_last_turn: bool = True,
) -> list[dict]:
    """Attach Anthropic ``cache_control`` breakpoints to system prompt + PR prefix + rolling tail.

    Never mutates caller ``messages``. Guarantees at most 3 breakpoints (under Anthropic's 4 limit).
    """
    if not messages or not is_anthropic_model(model):
        return messages

    copied: list[dict] = []
    for msg in messages:
        if isinstance(msg, dict):
            item = dict(msg)
            if "content" in item:
                item["content"] = _strip_cache_control_from_content(item["content"])
            copied.append(item)
        else:
            copied.append(msg)

    targets: list[int] = []
    first_system: int | None = None
    first_user: int | None = None
    last_cacheable: int | None = None

    for idx, msg in enumerate(copied):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = msg.get("content")
        has_content = bool(content.strip()) if isinstance(content, str) else bool(content)
        if not has_content:
            continue
        if role == "system" and first_system is None:
            first_system = idx
        elif role == "user" and first_user is None:
            first_user = idx
        if role in {"user", "tool"}:
            last_cacheable = idx

    if first_system is not None:
        targets.append(first_system)
    if first_user is not None:
        targets.append(first_user)
    if cache_last_turn and last_cacheable is not None and last_cacheable not in targets and len(copied) > 2:
        targets.append(last_cacheable)

    for idx in targets[:MAX_ANTHROPIC_CACHE_BREAKPOINTS]:
        copied[idx] = _mark_message_cacheable(copied[idx])
    return copied


def _int_field(obj: object, *names: str) -> int | None:
    if obj is None:
        return None
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _first_positive_int(obj: object, *names: str) -> int:
    if obj is None:
        return 0
    extra = None if isinstance(obj, dict) else getattr(obj, "model_extra", None)
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if val is None and isinstance(extra, dict):
            val = extra.get(name)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return 0


def extract_usage_tokens(response_or_usage: object) -> dict[str, int]:
    """Extract input, output, cache_read, and cache_creation token counts from a response or usage object."""
    usage = _field(response_or_usage, "usage")
    if usage is None:
        usage = response_or_usage
    if usage is None:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }
    input_tokens = _int_field(usage, "input_tokens", "prompt_tokens")
    output_tokens = _int_field(usage, "output_tokens", "completion_tokens")
    if input_tokens is None and output_tokens is None:
        total = _int_field(usage, "total_tokens") or 0
        input_tokens, output_tokens = 0, total
    else:
        input_tokens = input_tokens or 0
        output_tokens = output_tokens or 0

    prompt_details = _field(usage, "prompt_tokens_details") or _field(usage, "input_tokens_details")
    cache_read = (
        _first_positive_int(usage, "cache_read_input_tokens", "cache_read_tokens", "cached_tokens")
        or _first_positive_int(prompt_details, "cached_tokens", "cache_read_tokens", "cache_read_input_tokens")
    )
    cache_creation = (
        _first_positive_int(usage, "cache_creation_input_tokens", "cache_creation_tokens", "cache_write_tokens")
        or _first_positive_int(prompt_details, "cache_creation_tokens", "cache_write_tokens", "cache_creation_input_tokens")
    )
    return {
        "input_tokens": max(0, input_tokens),
        "output_tokens": max(0, output_tokens),
        "cache_read_tokens": max(0, cache_read),
        "cache_creation_tokens": max(0, cache_creation),
    }


def _pricing_for_model(model: str | None) -> tuple[float, float, float, float]:
    norm = normalize_model_name(model).lower()
    for prefix, rates in _MODEL_PRICING_PER_MTOK:
        if prefix in norm:
            return rates
    return (3.0, 15.0, 0.30, 3.75)


def estimate_cost_usd(
    model: str | None,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    response: object = None,
) -> float:
    """Estimate USD cost for one LLM call, accounting for Anthropic/OpenAI prompt cache discounts."""
    inp = max(0, int(input_tokens))
    out = max(0, int(output_tokens))
    c_read = max(0, int(cache_read_tokens))
    c_write = max(0, int(cache_creation_tokens))
    if response is not None:
        import sys
        litellm_mod = sys.modules.get("litellm")
        cost_fn = getattr(litellm_mod, "completion_cost", None) if litellm_mod is not None else None
        if callable(cost_fn):
            try:
                computed = float(cost_fn(completion_response=response))
                if computed > 0.0:
                    return computed
            except Exception:
                pass
        if not isinstance(response, dict) and litellm_mod is not None and model:
            token_cost_fn = getattr(litellm_mod, "cost_per_token", None)
            if callable(token_cost_fn) and (inp or out or c_read or c_write):
                try:
                    prompt_cost, completion_cost = token_cost_fn(
                        model=normalize_model_name(model),
                        prompt_tokens=inp,
                        completion_tokens=out,
                        cache_read_input_tokens=c_read,
                        cache_creation_input_tokens=c_write,
                    )
                    total = float(prompt_cost) + float(completion_cost)
                    if total > 0.0:
                        return total
                except Exception:
                    pass
    in_rate, out_rate, read_rate, write_rate = _pricing_for_model(model)
    # LiteLLM normalizes prompt_tokens to include cached + cache_creation tokens.
    uncached = max(0, inp - c_read - c_write) if (c_read + c_write) <= inp else inp
    return (
        uncached * in_rate
        + out * out_rate
        + c_read * read_rate
        + c_write * write_rate
    ) / 1_000_000.0


@dataclass
class ReviewCostTracker:
    """Per-review USD cost and prompt-cache accumulator with hard budget guard."""

    budget_usd: float = DEFAULT_REVIEW_MAX_COST_USD
    degrade_ratio: float = DEFAULT_COST_DEGRADE_RATIO
    cost_usd: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    degraded: bool = False
    budget_exceeded: bool = False
    models_used: list[str] = field(default_factory=list)
    sandbox_cost_usd: float = 0.0
    sandbox_seconds: float = 0.0
    sandbox_runs: int = 0

    def record_sandbox(
        self,
        plan: str | None,
        duration_seconds: float,
        *,
        cost_usd: float | None = None,
    ) -> float:
        secs = max(0.0, float(duration_seconds or 0.0))
        run_cost = (
            max(0.0, float(cost_usd))
            if cost_usd is not None
            else estimate_sandbox_cost_usd(plan, secs)
        )
        self.sandbox_runs += 1
        self.sandbox_seconds += secs
        self.sandbox_cost_usd += run_cost
        self.cost_usd += run_cost
        if self.budget_usd > 0 and self.cost_usd >= self.budget_usd:
            self.budget_exceeded = True
        return run_cost

    def record_call(
        self,
        model: str | None,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        cost_usd: float | None = None,
        response: object = None,
    ) -> float:
        call_cost = (
            float(cost_usd)
            if cost_usd is not None
            else estimate_cost_usd(
                model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
                response=response,
            )
        )
        self.llm_calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.cache_read_tokens += max(0, int(cache_read_tokens))
        self.cache_creation_tokens += max(0, int(cache_creation_tokens))
        self.cost_usd += max(0.0, call_cost)
        norm = normalize_model_name(model)
        if norm and norm not in self.models_used:
            self.models_used.append(norm)
        if self.budget_usd > 0 and self.cost_usd >= self.budget_usd:
            self.budget_exceeded = True
        return call_cost

    def should_degrade(self) -> bool:
        return self.budget_usd > 0 and self.cost_usd >= (self.budget_usd * self.degrade_ratio)

    def is_over_budget(self) -> bool:
        return self.budget_usd > 0 and self.cost_usd >= self.budget_usd

    def merge_from(self, other: "ReviewCostTracker | None") -> None:
        """Accumulate another tracker's totals into this tracker (for plan/session logging only)."""
        if other is None or other is self:
            return
        self.llm_calls += int(other.llm_calls)
        self.input_tokens += int(other.input_tokens)
        self.output_tokens += int(other.output_tokens)
        self.cache_read_tokens += int(other.cache_read_tokens)
        self.cache_creation_tokens += int(other.cache_creation_tokens)
        self.cost_usd += max(0.0, float(other.cost_usd))
        self.sandbox_runs += int(other.sandbox_runs)
        self.sandbox_seconds += max(0.0, float(other.sandbox_seconds))
        self.sandbox_cost_usd += max(0.0, float(other.sandbox_cost_usd))
        for model_name in other.models_used:
            if model_name and model_name not in self.models_used:
                self.models_used.append(model_name)
        if other.degraded:
            self.degraded = True
        if other.budget_exceeded or self.is_over_budget():
            self.budget_exceeded = True

    def span_attributes(self) -> dict[str, object]:
        attrs: dict[str, object] = {
            "review.cost_usd": round(self.cost_usd, 6),
            "review.budget_usd": float(self.budget_usd),
            "review.llm_calls": int(self.llm_calls),
            "review.input_tokens": int(self.input_tokens),
            "review.output_tokens": int(self.output_tokens),
            "review.cache_read_tokens": int(self.cache_read_tokens),
            "review.cache_creation_tokens": int(self.cache_creation_tokens),
            "review.budget_degraded": bool(self.degraded),
        }
        if self.budget_exceeded:
            attrs["review.budget_exceeded"] = True
        if self.sandbox_runs > 0 or self.sandbox_cost_usd > 0.0:
            attrs["review.sandbox_cost_usd"] = round(self.sandbox_cost_usd, 6)
            attrs["review.sandbox_seconds"] = round(self.sandbox_seconds, 2)
            attrs["review.sandbox_runs"] = int(self.sandbox_runs)
        return attrs


_ACTIVE_COST_TRACKER: contextvars.ContextVar[ReviewCostTracker | None] = contextvars.ContextVar(
    "contributor_bot_active_cost_tracker", default=None
)


def active_cost_tracker() -> ReviewCostTracker | None:
    """Return the active per-review cost tracker, if any."""
    return _ACTIVE_COST_TRACKER.get()


@contextmanager
def cost_tracking_scope(
    budget_usd: float = DEFAULT_REVIEW_MAX_COST_USD,
    *,
    degrade_ratio: float = DEFAULT_COST_DEGRADE_RATIO,
    reuse_existing: bool = True,
):
    """Bind a ``ReviewCostTracker`` for a PR review run (reusing an outer tracker when nested)."""
    existing = _ACTIVE_COST_TRACKER.get()
    if reuse_existing and existing is not None:
        yield existing
        return
    tracker = ReviewCostTracker(budget_usd=float(budget_usd), degrade_ratio=float(degrade_ratio))
    token = _ACTIVE_COST_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_COST_TRACKER.reset(token)

_SYSTEM_BASE = (
    "You review pull requests for BerriAI/litellm. "
    "Your notes are posted in Discord only. Do not approve, request changes, or sound like a GitHub review. "
    "Write like an experienced, friendly LiteLLM maintainer: conversational first person ('I'd...'), direct about what blocks merge, "
    "briefly explaining why with concrete fixes, and asking a question when unsure instead of asserting. "
    "No bot-speak, no verdict labels or severity tags in prose, no headings, no emojis, no em-dashes, no harsh wording, and no all-caps. "
    "Return one JSON object and nothing else, with keys "
    f"verdict (one of: '{VERDICT_LOOKS_GOOD}', '{VERDICT_NEEDS_WORK}', '{VERDICT_BELOW_STANDARDS}') "
    "and findings (0 to 5 short objects {path, line, reason, suggestion}; empty array when looks good). "
    "For non-clean verdicts, every finding must include a concrete non-empty suggestion saying what the PR should do instead "
    "(exact file, class/function, or change, keeping problem + fix to one or two short sentences). "
    "No markdown fences."
)


def _system_prompt() -> str:
    return f"{_SYSTEM_BASE}\n\n=== LITELLM CODE QUALITY STANDARDS ===\n{load_review_standards()}"


_SYSTEM = _system_prompt()


def chunk_diff(diff: str, *, chunk_chars: int = DIFF_CHUNK_CHARS, max_chunks: int = DIFF_MAX_CHUNKS) -> tuple[list[str], list[str]]:
    """Split a unified diff on file boundaries. Return ``(chunks, omitted file headers)``."""
    text = diff or ""
    if not text.strip():
        return [], []
    files = [part for part in re.split(r"(?=^diff --git )", text, flags=re.M) if part.strip()]
    if not files:
        files = [text]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    omitted: list[str] = []

    def header(part: str) -> str:
        line = part.splitlines()[0] if part.splitlines() else "diff"
        return line[:120]

    def flush() -> None:
        nonlocal current, size
        if current:
            chunks.append("".join(current))
            current = []
            size = 0

    for part in files:
        if len(chunks) >= max_chunks:
            omitted.append(header(part))
            continue
        if len(part) > chunk_chars:
            flush()
            if len(chunks) >= max_chunks:
                omitted.append(header(part))
                continue
            chunks.append(part[:chunk_chars] + "\n(file diff truncated)\n")
            continue
        if current and size + len(part) > chunk_chars:
            flush()
            if len(chunks) >= max_chunks:
                omitted.append(header(part))
                continue
        current.append(part)
        size += len(part)
    if current:
        if len(chunks) < max_chunks:
            flush()
        else:
            omitted.extend(header(part) for part in current)
    return chunks, omitted


def parse_review_json(text: str) -> dict:
    """Accept a JSON object, fenced or not. Prose becomes the summary."""
    raw = text or ""
    match = re.search(r"\{.*\}", raw, flags=re.S)
    data = None
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        summary = re.sub(r"\s+", " ", raw).strip()
        return {
            "verdict": VERDICT_NEEDS_WORK,
            "findings": [],
            "summary": summary[:800] or "no written summary",
            "risks": [],
            "missing_tests": [],
            "checklist": [],
        }

    def strings(key: str) -> list[str]:
        value = data.get(key)
        if isinstance(value, str):
            items = [value]
        elif isinstance(value, list):
            items = [str(item) for item in value]
        else:
            items = []
        cleaned = []
        for item in items:
            item = re.sub(r"\s+", " ", item).strip()
            if item:
                cleaned.append(item[:240])
        return cleaned[:5]

    raw_findings = data.get("findings")
    findings: list[str] = []
    if isinstance(raw_findings, list):
        for item in raw_findings[:5]:
            bullet = format_finding_bullet(item)
            if bullet:
                findings.append(bullet)
    verdict = normalize_verdict(data.get("verdict"))
    if verdict is None:
        verdict = VERDICT_NEEDS_WORK if findings else VERDICT_LOOKS_GOOD

    summary = data.get("summary") if isinstance(data.get("summary"), str) else ""
    summary = re.sub(r"\s+", " ", summary).strip()[:800]
    return {
        "verdict": verdict,
        "findings": findings,
        "summary": summary or "no written summary",
        "risks": strings("risks"),
        "missing_tests": strings("missing_tests"),
        "checklist": strings("checklist"),
    }


def complete_litellm(
    model: str,
    messages: list[dict],
    *,
    timeout: float = 60.0,
    metadata: dict | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    enable_prompt_caching: bool = True,
    meta_out: dict | None = None,
) -> str:
    """One ``litellm.completion`` call. Provider keys come from the process environment."""
    try:
        import litellm
    except ImportError as error:
        raise RuntimeError("litellm is not installed") from error
    configure_litellm_tracing()
    from aria.core.routing import supports_custom_temperature

    prepared_messages = (
        inject_anthropic_cache_control(messages, model)
        if enable_prompt_caching
        else messages
    )
    kwargs: dict = {
        "model": model,
        "messages": prepared_messages,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "drop_params": True,
    }
    if supports_custom_temperature(model):
        kwargs["temperature"] = temperature
    if metadata:
        kwargs["metadata"] = metadata
    attach_litellm_parent_span(kwargs, metadata=metadata)
    response = litellm.completion(**kwargs)
    toks = extract_usage_tokens(response)
    tracker = active_cost_tracker()
    if tracker is not None:
        tracker.record_call(
            model,
            input_tokens=toks["input_tokens"],
            output_tokens=toks["output_tokens"],
            cache_read_tokens=toks["cache_read_tokens"],
            cache_creation_tokens=toks["cache_creation_tokens"],
            response=response,
        )
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        raise RuntimeError("litellm returned an empty review")
    first_choice = choices[0]
    finish_reason = getattr(first_choice, "finish_reason", None)
    if finish_reason is None and isinstance(first_choice, dict):
        finish_reason = first_choice.get("finish_reason")
    if isinstance(meta_out, dict):
        meta_out["finish_reason"] = str(finish_reason or "").strip().lower()
        meta_out["output_tokens"] = int(toks.get("output_tokens") or 0)
    message = getattr(first_choice, "message", None)
    if message is None and isinstance(first_choice, dict):
        message = first_choice.get("message") or {}
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict):
                texts.append(str(part.get("text") or ""))
            else:
                texts.append(str(getattr(part, "text", part)))
        content = "".join(texts)
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("litellm returned an empty review")
    return content


@dataclass(frozen=True)
class ResponseToolCall:
    call_id: str
    name: str
    arguments: str
    parsed_arguments: dict | None = None


@dataclass(frozen=True)
class ResponsesResult:
    id: str | None
    text: str
    tool_calls: tuple[ResponseToolCall, ...] = ()
    raw: object = None
    finish_reason: str = ""


_TRUNCATION_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens", "incomplete"})


def is_truncated_finish_reason(finish_reason: str | None) -> bool:
    """True when the model stopped because it hit the output token cap."""
    return str(finish_reason or "").strip().lower() in _TRUNCATION_FINISH_REASONS


def _extract_responses_finish_reason(response: object, output_items: object = ()) -> str:
    """Extract normalized finish/stop/incomplete reason from a Responses API payload."""
    if response is None:
        return ""
    for key in ("finish_reason", "stop_reason"):
        val = _field(response, key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    incomplete_details = _field(response, "incomplete_details")
    if incomplete_details is not None:
        reason = _field(incomplete_details, "reason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip().lower()
    status = str(_field(response, "status") or "").strip().lower()
    if status == "incomplete":
        return "incomplete"
    choices = _field(response, "choices")
    if isinstance(choices, (list, tuple)) and choices:
        first_fr = _field(choices[0], "finish_reason")
        if isinstance(first_fr, str) and first_fr.strip():
            return first_fr.strip().lower()
    items = output_items or _field(response, "output") or ()
    for item in items:
        if str(_field(item, "status") or "").strip().lower() == "incomplete":
            return "incomplete"
    return ""


def _result_finish_reason(res: ResponsesResult) -> str:
    direct = str(getattr(res, "finish_reason", "") or "").strip().lower()
    if direct:
        return direct
    if res.raw is not None:
        return _extract_responses_finish_reason(res.raw)
    return ""


def _field(obj: object, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_json_dict(raw: str) -> dict | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        loaded = json.loads(raw[start : end + 1])
    except ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def parse_responses_output(response: object) -> ResponsesResult:
    """Normalize a ``litellm.responses`` response into text, tool calls, and response ID."""
    raw_id = _field(response, "id")
    resp_id = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else None
    output_items = _field(response, "output") or ()
    text_parts: list[str] = []
    tool_calls: list[ResponseToolCall] = []

    for item in output_items:
        item_type = str(_field(item, "type") or "").strip().lower()
        if item_type == "function_call":
            name = str(_field(item, "name") or "").strip()
            call_id = str(_field(item, "call_id") or _field(item, "id") or "").strip()
            raw_args = _field(item, "arguments")
            if isinstance(raw_args, dict):
                args_str = json.dumps(raw_args)
                parsed_args: dict | None = raw_args
            else:
                args_str = str(raw_args or "")
                parsed_args = _extract_json_dict(args_str)
            if name:
                tool_calls.append(
                    ResponseToolCall(
                        call_id=call_id or f"call_{len(tool_calls) + 1}",
                        name=name,
                        arguments=args_str,
                        parsed_arguments=parsed_args,
                    )
                )
        elif item_type == "message":
            content_list = _field(item, "content") or ()
            if isinstance(content_list, str):
                text_parts.append(content_list)
            else:
                for part in content_list:
                    part_type = str(_field(part, "type") or "").strip().lower()
                    if part_type in ("", "output_text", "text"):
                        part_text = _field(part, "text")
                        if isinstance(part_text, str) and part_text:
                            text_parts.append(part_text)
        elif item_type in ("output_text", "text"):
            item_text = _field(item, "text")
            if isinstance(item_text, str) and item_text:
                text_parts.append(item_text)

    combined_text = "".join(text_parts).strip()
    if not combined_text:
        output_text = _field(response, "output_text")
        if isinstance(output_text, str) and output_text.strip():
            combined_text = output_text.strip()
    finish_reason = _extract_responses_finish_reason(response, output_items)
    return ResponsesResult(
        id=resp_id,
        text=combined_text,
        tool_calls=tuple(tool_calls),
        raw=response,
        finish_reason=finish_reason,
    )


def _is_previous_response_id_error(error: BaseException) -> bool:
    text = str(error).lower()
    return any(
        hint in text
        for hint in (
            "previous_response_id",
            "previous response",
            "no tool output found",
            "tool_result",
            "tool_use",
            "unexpected tool",
        )
    )


_LOST_CONTEXT_RE = re.compile(
    r"(?i)\b(?:"
    r"no\s+(?:user\s+)?(?:message|question|input|prompt|query)\s+(?:was\s+)?(?:received|provided|found|given|present|supplied)"
    r"|(?:did\s+not|didn['’]?t|have\s+not|haven['’]?t)\s+receive\s+(?:a\s+|any\s+)?(?:user\s+)?(?:message|question|input|prompt)"
    r"|missing\s+(?:the\s+|a\s+)?(?:user\s+)?(?:message|question|input|prompt)"
    r"|no\s+(?:user\s+)?(?:message|question)\s+to\s+(?:answer|respond\s+to)"
    r"|(?:user\s+)?(?:message|question|input)\s+(?:was\s+|is\s+)?(?:missing|empty)"
    r")\b"
)


def is_lost_context_response(parsed: dict | None, raw_text: str = "") -> bool:
    """True when the model reports it received no user message/question (broken chain state)."""
    candidates: list[str] = []
    if isinstance(parsed, dict):
        for key in ("reply", "reason", "summary", "error"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val)
    if isinstance(raw_text, str) and raw_text.strip():
        candidates.append(raw_text)
    return any(_LOST_CONTEXT_RE.search(text) for text in candidates)


def _is_unsupported_temperature_error(error: BaseException) -> bool:
    name = type(error).__name__.lower()
    text = str(error).lower()
    if "temperature" not in text:
        return False
    return "unsupportedparam" in name or "does not support" in text or "only temperature" in text


def responses_litellm(
    model: str,
    input_data: str | list[dict],
    *,
    instructions: str | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    previous_response_id: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 700,
    timeout: float = 60.0,
    metadata: dict | None = None,
) -> ResponsesResult:
    """One ``litellm.responses`` call instrumented natively by ``LiteLLMInstrumentor``."""
    try:
        import litellm
    except ImportError as error:
        raise RuntimeError("litellm is not installed") from error
    configure_litellm_tracing()
    from aria.core.routing import supports_custom_temperature

    kwargs: dict = {
        "model": model,
        "input": input_data,
        "max_output_tokens": max_output_tokens,
        "timeout": timeout,
        "drop_params": True,
    }
    if supports_custom_temperature(model):
        kwargs["temperature"] = temperature
    if instructions:
        kwargs["instructions"] = instructions
    if tools:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    if previous_response_id:
        kwargs["previous_response_id"] = previous_response_id
    if metadata:
        kwargs["metadata"] = metadata
    attach_litellm_parent_span(kwargs, metadata=metadata)
    try:
        response = litellm.responses(**kwargs)
    except Exception as error:
        if "temperature" in kwargs and _is_unsupported_temperature_error(error):
            retry_kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
            response = litellm.responses(**retry_kwargs)
        else:
            raise
    tracker = active_cost_tracker()
    if tracker is not None:
        toks = extract_usage_tokens(response)
        tracker.record_call(
            model,
            input_tokens=toks["input_tokens"],
            output_tokens=toks["output_tokens"],
            cache_read_tokens=toks["cache_read_tokens"],
            cache_creation_tokens=toks["cache_creation_tokens"],
            response=response,
        )
    return parse_responses_output(response)


_DEFAULT_DECISION_ACTION_ENUM = frozenset({"reply", "flag_maintainer", "silent"})


def _decision_action_enum_values(tools: list[dict], decision_tool_name: str) -> frozenset[str]:
    """Return valid ``action`` enum values declared on ``decision_tool_name``."""
    found_tool = False
    values: set[str] = set()
    for tool in tools or ():
        if not isinstance(tool, dict) or tool.get("name") != decision_tool_name:
            continue
        found_tool = True
        params = tool.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        action_prop = props.get("action") if isinstance(props, dict) else None
        raw_enum = action_prop.get("enum") if isinstance(action_prop, dict) else None
        if isinstance(raw_enum, (list, tuple)):
            for item in raw_enum:
                if isinstance(item, str) and item.strip():
                    values.add(item.strip())
    if found_tool:
        return frozenset(values)
    return _DEFAULT_DECISION_ACTION_ENUM


def _decision_required_fields(tools: list[dict], decision_tool_name: str) -> tuple[str, ...]:
    """Return required parameter field names declared on ``decision_tool_name``."""
    for tool in tools or ():
        if not isinstance(tool, dict) or tool.get("name") != decision_tool_name:
            continue
        params = tool.get("parameters")
        raw_req = params.get("required") if isinstance(params, dict) else None
        if isinstance(raw_req, (list, tuple)):
            return tuple(str(f).strip() for f in raw_req if isinstance(f, str) and f.strip())
    return ()


def _decision_incompleteness_reason(
    *,
    found_decision: bool,
    parsed_dec: dict | None,
    finish_reason: str,
    required_fields: tuple[str, ...],
    action_enum_values: frozenset[str],
) -> str:
    """Return a non-empty reason string when a decision turn is truncated or incomplete."""
    if is_truncated_finish_reason(finish_reason):
        return f"truncated_output:{finish_reason}"
    if found_decision:
        if not isinstance(parsed_dec, dict):
            return "unparseable_decision_args"
        if action_enum_values:
            action = str(parsed_dec.get("action") or "").strip().lower()
            if not action or action not in action_enum_values:
                return "missing_or_invalid_action"
            if action == "reply":
                if not str(parsed_dec.get("reply") or "").strip():
                    return "missing_reply_text"
                missing = [
                    f for f in required_fields
                    if f not in parsed_dec or parsed_dec.get(f) is None
                ]
                if missing:
                    return f"missing_required_fields:{','.join(missing)}"
        elif required_fields:
            # Check key presence only so nullable required fields (e.g. discord_id: null) remain valid.
            missing = [f for f in required_fields if f not in parsed_dec]
            if missing:
                return f"missing_required_fields:{','.join(missing)}"
        return ""
    if not isinstance(parsed_dec, dict):
        return "no_decision_tool_call"
    if action_enum_values:
        action = str(parsed_dec.get("action") or "").strip().lower()
        if action == "reply" and not str(parsed_dec.get("reply") or "").strip():
            return "missing_reply_text"
    return ""


def run_responses_pipeline(
    model: str,
    *,
    instructions: str,
    user_input: str,
    tools: list[dict],
    decision_tool_name: str,
    lookup_handlers: dict | None = None,
    previous_response_id: str | None = None,
    previous_call_id: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 700,
    timeout: float = 60.0,
    metadata: dict | None = None,
    max_lookup_rounds: int = 1,
    responses_fn=None,
) -> tuple[dict | None, str, str | None, str | None]:
    """Run a deterministic Responses API decision step with optional lookup tools and ``previous_response_id``.

    Code controls step order:
    1. Call ``litellm.responses`` with structured decision tool + optional lookup tools.
    2. If the model calls a lookup tool, execute it inside an OpenInference ``TOOL`` span
       and feed the ``function_call_output`` back with ``previous_response_id`` to obtain
       the final structured decision via ``decision_tool_name``.
    3. Return ``(parsed_decision_dict, raw_text, response_id, decision_call_id)``.
    """
    from aria.core.routing import is_always_thinking_model

    caller = responses_fn or responses_litellm
    handlers = lookup_handlers or {}
    always_thinking = is_always_thinking_model(model)
    action_enum_values = _decision_action_enum_values(tools, decision_tool_name)
    required_fields = _decision_required_fields(tools, decision_tool_name)
    decision_only_tools = [
        t for t in (tools or ()) if isinstance(t, dict) and t.get("name") == decision_tool_name
    ] or list(tools or ())

    if always_thinking:
        initial_tool_choice: str | dict = "auto"
    else:
        initial_tool_choice = (
            "required" if handlers else {"type": "function", "name": decision_tool_name}
        )
    stateless_history: list[dict] = [{"role": "user", "content": user_input}]
    used_previous_response_id = False

    if previous_response_id:
        if previous_call_id:
            chained_input: str | list[dict] = [
                {
                    "type": "function_call_output",
                    "call_id": previous_call_id,
                    "output": json.dumps({"recorded": True}),
                },
                {"role": "user", "content": user_input},
            ]
        else:
            chained_input = user_input
        try:
            result = caller(
                model,
                chained_input,
                instructions=instructions,
                tools=tools,
                tool_choice=initial_tool_choice,
                previous_response_id=previous_response_id,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                timeout=timeout,
                metadata=metadata,
            )
            used_previous_response_id = True
        except Exception as error:
            if not _is_previous_response_id_error(error):
                raise
            result = caller(
                model,
                list(stateless_history),
                instructions=instructions,
                tools=tools,
                tool_choice=initial_tool_choice,
                previous_response_id=None,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                timeout=timeout,
                metadata=metadata,
            )
    else:
        result = caller(
            model,
            list(stateless_history),
            instructions=instructions,
            tools=tools,
            tool_choice=initial_tool_choice,
            previous_response_id=None,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            metadata=metadata,
        )

    def _extract_decision(res: ResponsesResult) -> tuple[bool, dict | None, str, str | None, str | None]:
        for tc in res.tool_calls:
            if tc.name == decision_tool_name:
                parsed = tc.parsed_arguments
                if parsed is None and tc.arguments:
                    parsed = _extract_json_dict(tc.arguments)
                return True, parsed, tc.arguments, res.id, tc.call_id
        for tc in res.tool_calls:
            if tc.name not in handlers and tc.name in action_enum_values:
                raw_parsed = tc.parsed_arguments
                if raw_parsed is None and tc.arguments:
                    raw_parsed = _extract_json_dict(tc.arguments)
                args = dict(raw_parsed) if isinstance(raw_parsed, dict) else {}
                reply_val = args.get("reply")
                if reply_val is None:
                    reply_val = res.text.strip() if tc.name == "reply" and (res.text or "").strip() else ""
                default_conf = 0.8 if tc.name == "reply" and str(reply_val).strip() else 0.0
                coerced: dict = {
                    "action": tc.name,
                    "confidence": args.get("confidence", default_conf),
                    "reply": reply_val,
                    "citations": args.get("citations", []),
                }
                for key, value in args.items():
                    if key not in coerced:
                        coerced[key] = value
                logging.warning(
                    "Coercing action-named tool call %r to %s(action=%r)",
                    tc.name,
                    decision_tool_name,
                    tc.name,
                )
                return True, coerced, tc.arguments or json.dumps(coerced, ensure_ascii=False), res.id, tc.call_id
        return False, _extract_json_dict(res.text), res.text, res.id, None

    retried_stateless = False
    retried_decision_nudge = False
    rounds = 0
    while True:
        finish_reason = _result_finish_reason(result)
        truncated = is_truncated_finish_reason(finish_reason)
        found_decision, parsed_dec, raw_dec, resp_id, call_id = _extract_decision(result)
        requested_lookups = [
            tc
            for tc in result.tool_calls
            if tc.name in handlers and not (truncated and tc.parsed_arguments is None)
        ]

        if found_decision or not requested_lookups or rounds >= max(0, int(max_lookup_rounds)):
            if is_lost_context_response(parsed_dec, raw_dec):
                if used_previous_response_id and not retried_stateless:
                    retried_stateless = True
                    used_previous_response_id = False
                    if always_thinking:
                        retry_choice: str | dict = "auto"
                    elif rounds >= max(0, int(max_lookup_rounds)):
                        retry_choice = {"type": "function", "name": decision_tool_name}
                    else:
                        retry_choice = initial_tool_choice
                    result = caller(
                        model,
                        list(stateless_history),
                        instructions=instructions,
                        tools=tools,
                        tool_choice=retry_choice,
                        previous_response_id=None,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        timeout=timeout,
                        metadata=metadata,
                    )
                    continue
                raise RuntimeError("responses_pipeline_lost_context: model reported missing user message")

            incompleteness = _decision_incompleteness_reason(
                found_decision=found_decision,
                parsed_dec=parsed_dec,
                finish_reason=finish_reason,
                required_fields=required_fields,
                action_enum_values=action_enum_values,
            )
            if incompleteness and not retried_decision_nudge:
                retried_decision_nudge = True
                used_previous_response_id = False
                retry_max_output_tokens = max(
                    int(max_output_tokens) * 2,
                    8000 if always_thinking else 3000,
                )
                logging.warning(
                    "Responses pipeline %s decision incomplete (%s, finish_reason=%s) on %s; "
                    "retrying once with max_output_tokens=%d (was %d)",
                    decision_tool_name,
                    incompleteness,
                    finish_reason or "none",
                    model,
                    retry_max_output_tokens,
                    int(max_output_tokens),
                )
                if (result.text or "").strip():
                    stateless_history.append({"role": "assistant", "content": result.text})
                for idx, tc in enumerate(result.tool_calls):
                    nudge_call_id = tc.call_id or f"call_nudge_{rounds}_{idx}"
                    # Sanitize truncated/unparseable JSON before replaying so Anthropic/OpenAI
                    # never reject the retry history with HTTP 400.
                    safe_args = (
                        tc.arguments
                        if (tc.arguments and _extract_json_dict(tc.arguments) is not None)
                        else "{}"
                    )
                    stateless_history.append({
                        "type": "function_call",
                        "call_id": nudge_call_id,
                        "name": tc.name,
                        "arguments": safe_args,
                    })
                    stateless_history.append({
                        "type": "function_call_output",
                        "call_id": nudge_call_id,
                        "output": json.dumps(
                            {
                                "error": incompleteness,
                                "message": f"call {decision_tool_name} now with complete required fields",
                            },
                            ensure_ascii=False,
                        ),
                    })
                fields_hint = ", ".join(required_fields) if required_fields else "reply and citations"
                if truncated or found_decision:
                    nudge_text = (
                        f"Your previous {decision_tool_name} call was truncated or incomplete ({incompleteness}). "
                        f"Keep reasoning concise and emit the complete {decision_tool_name} call now "
                        f"with all required fields ({fields_hint})."
                    )
                else:
                    nudge_text = (
                        f"Call {decision_tool_name} now with your final structured decision "
                        f"including all required fields ({fields_hint})."
                    )
                stateless_history.append({
                    "role": "user",
                    "content": nudge_text,
                })
                nudge_choice: str | dict = (
                    "auto" if always_thinking else {"type": "function", "name": decision_tool_name}
                )
                result = caller(
                    model,
                    list(stateless_history),
                    instructions=instructions,
                    tools=decision_only_tools,
                    tool_choice=nudge_choice,
                    previous_response_id=None,
                    temperature=temperature,
                    max_output_tokens=retry_max_output_tokens,
                    timeout=timeout,
                    metadata=metadata,
                )
                continue

            if incompleteness:
                logging.warning(
                    "Responses pipeline %s remained incomplete after retry (%s, finish_reason=%s) on %s",
                    decision_tool_name,
                    incompleteness,
                    finish_reason or "none",
                    model,
                )
                if isinstance(parsed_dec, dict):
                    flagged = dict(parsed_dec)
                    flagged["_incomplete_reason"] = incompleteness
                    if finish_reason:
                        flagged["_finish_reason"] = finish_reason
                    return flagged, raw_dec, resp_id, call_id
                if found_decision or truncated:
                    return None, "", resp_id, call_id
            return parsed_dec, raw_dec, resp_id, call_id

        rounds += 1
        if (result.text or "").strip():
            stateless_history.append({"role": "assistant", "content": result.text})
        for idx, tc in enumerate(requested_lookups):
            effective_call_id = tc.call_id or f"call_lookup_{rounds}_{idx}"
            stateless_history.append({
                "type": "function_call",
                "call_id": effective_call_id,
                "name": tc.name,
                "arguments": tc.arguments or "{}",
            })
            args = tc.parsed_arguments if isinstance(tc.parsed_arguments, dict) else {}
            with tool_span(
                tc.name,
                input_value=args,
                attributes={"tool.name": tc.name},
            ) as tspan:
                try:
                    raw_out = handlers[tc.name](args)
                    out_str = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
                except Exception as error:
                    out_str = json.dumps({"error": str(error)[:240]}, ensure_ascii=False)
                tspan.set_output(out_str[:2000])
            stateless_history.append({
                "type": "function_call_output",
                "call_id": effective_call_id,
                "output": out_str,
            })

        is_final_turn = rounds >= max_lookup_rounds
        if always_thinking:
            next_choice: str | dict = "auto"
        elif is_final_turn:
            next_choice = {"type": "function", "name": decision_tool_name}
        else:
            next_choice = "required"
        next_tools = decision_only_tools if (always_thinking and is_final_turn) else tools
        # Always send full stateless history (user prompt + prior tool calls + tool outputs)
        # on follow-up turns so non-OpenAI providers (e.g. Anthropic via LiteLLM) never lose
        # the original user question when chaining after a tool call.
        used_previous_response_id = False
        result = caller(
            model,
            list(stateless_history),
            instructions=instructions,
            tools=next_tools,
            tool_choice=next_choice,
            previous_response_id=None,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            metadata=metadata,
        )


def _chunk_messages(chunk: str, index: int, total: int) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": (
                f"diff part {index} of {total}. reply with the json object only.\n\n{chunk}"
            ),
        },
    ]


def _merge_messages(notes: list[str], omitted: list[str]) -> list[dict]:
    omitted_line = ", ".join(omitted[:20]) if omitted else "none"
    partials = "\n\n".join(f"partial {index}:\n{note}" for index, note in enumerate(notes, start=1))
    return [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": (
                "combine these partial reviews of one pull request into one json object. "
                "drop duplicates. mention a truncated diff in the summary if needed.\n"
                f"files not included: {omitted_line}\n\n{partials}"
            ),
        },
    ]


def run_llm_review(diff: str, model: str, complete=None, *, session_id: str | None = None) -> dict:
    """Review a diff in at most a few chunks, then one combined JSON object."""
    if complete is None:
        metadata = build_trace_metadata(current_agent_name() or AGENT_PR_REVIEW, session_id=session_id)
        complete = lambda m, msgs: complete_litellm(m, msgs, metadata=metadata)
    chunks, omitted = chunk_diff(diff)
    if not chunks:
        return {
            "summary": "no diff text to review",
            "risks": [],
            "missing_tests": [],
            "checklist": ["check the files tab, the diff was empty"],
            "omitted": omitted,
        }
    notes = [
        complete(model, _chunk_messages(chunk, index, len(chunks)))
        for index, chunk in enumerate(chunks, start=1)
    ]
    if len(notes) == 1 and not omitted:
        parsed = parse_review_json(notes[0])
    else:
        parsed = parse_review_json(complete(model, _merge_messages(notes, omitted)))
    parsed["omitted"] = omitted
    return parsed
