"""Native LiteLLM Lens tracing (``litellm.callbacks = ["lens"]`` + ``litellm.trace_agent``).

Tracing stays completely off (zero third-party imports, no-op spans) unless
both ``LENS_URL`` and ``LENS_TRACING_KEY`` are set in the environment (or a
test ``TracerProvider`` is installed explicitly via ``install_tracer_provider``).

When configured, enables LiteLLM's built-in ``"lens"`` callback and wraps each
logical unit of work in ``litellm.trace_agent(...)`` under one of five clear
agent names:
  - ``aria-pr-review``
  - ``aria-pr-recheck``
  - ``aria-support``
  - ``aria-router``
  - ``aria-engagement``

If ``litellm`` is not installed or lacks ``trace_agent`` / ``"lens"`` callback
support, tracing degrades cleanly to a no-op so the bot still starts.
"""

from __future__ import annotations

import atexit
import contextvars
import json
import logging
import os
import re
import sys
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from urllib.parse import urlsplit, urlunsplit

OPENINFERENCE_SPAN_KIND_ATTR = "openinference.span.kind"
OPENINFERENCE_SPAN_KIND_AGENT = "AGENT"
OPENINFERENCE_SPAN_KIND_CHAIN = "CHAIN"
OPENINFERENCE_SPAN_KIND_TOOL = "TOOL"
OPENINFERENCE_SPAN_KIND_RETRIEVER = "RETRIEVER"
OPENINFERENCE_SPAN_KIND_LLM = "LLM"
OPENINFERENCE_AGENT_NAME_ATTR = "agent.name"
GEN_AI_AGENT_NAME_ATTR = "gen_ai.agent.name"
OPENINFERENCE_TOOL_NAME_ATTR = "tool.name"
OPENINFERENCE_LLM_MODEL_ATTR = "llm.model_name"
OPENINFERENCE_SESSION_ID_ATTR = "session.id"
OPENINFERENCE_USER_ID_ATTR = "user.id"
OPENINFERENCE_METADATA_ATTR = "metadata"
OPENINFERENCE_TAGS_ATTR = "tag.tags"
OPENINFERENCE_CONVERSATION_ID_ATTR = "conversation.id"
OPENINFERENCE_INPUT_VALUE_ATTR = "input.value"
OPENINFERENCE_INPUT_MIME_ATTR = "input.mime_type"
OPENINFERENCE_OUTPUT_VALUE_ATTR = "output.value"
OPENINFERENCE_OUTPUT_MIME_ATTR = "output.mime_type"
AGENT_SOURCE_TYPE_ATTR = "agent.source.type"
AGENT_SOURCE_URL_ATTR = "agent.source.url"
AGENT_SOURCE_TITLE_ATTR = "agent.source.title"

AGENT_PR_REVIEW = "aria-pr-review"
AGENT_PR_RECHECK = "aria-pr-recheck"
AGENT_SUPPORT = "aria-support"
AGENT_ROUTER = "aria-router"
AGENT_ENGAGEMENT = "aria-engagement"
TOP_LEVEL_AGENTS = frozenset({
    AGENT_PR_REVIEW,
    AGENT_PR_RECHECK,
    AGENT_SUPPORT,
    AGENT_ROUTER,
    AGENT_ENGAGEMENT,
})

_DEFAULT_SERVICE_NAME = "aria-litellm-discord"
_MAX_SPAN_VALUE_CHARS = 4000
_MAX_SOURCE_TITLE_CHARS = 80
_AGENT_FLUSH_TIMEOUT_MS = 30_000
_MODEL_DATE_SUFFIX_RE = re.compile(r"-(?:20\d{6}|20\d{2}-\d{2}-\d{2})$")

_guard = threading.Lock()
_configured = False
_native_lens_enabled = False
_tracer_provider = None
_tracer = None
_atexit_registered = False

_MAX_TRACE_SESSIONS = 2048
_trace_sessions_lock = threading.Lock()
_trace_sessions: OrderedDict[int, str] = OrderedDict()
_session_processor_providers: weakref.WeakSet = weakref.WeakSet()

_ACTIVE_AGENT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "contributor_bot_active_agent", default=None
)
_ACTIVE_AGENT_SPAN_HANDLE: contextvars.ContextVar[_SpanHandle | None] = contextvars.ContextVar(
    "contributor_bot_active_agent_span_handle", default=None
)
_ACTIVE_SPAN_HANDLE: contextvars.ContextVar[_SpanHandle | None] = contextvars.ContextVar(
    "contributor_bot_active_span_handle", default=None
)
_ACTIVE_SESSION_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "contributor_bot_active_session_id", default=""
)
_ACTIVE_USER_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "contributor_bot_active_user_id", default=""
)
_CAPTURED_TRACE_IDS: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "contributor_bot_captured_trace_ids", default=None
)


def _is_snowflake(value: object) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return stripped.isdigit() and 1 <= len(stripped) <= 20 and not stripped.startswith("0")


def discord_source_url(
    guild_id: object,
    channel_id: object,
    message_id: object = None,
) -> str:
    """Build a Discord permalink (``https://discord.com/channels/<guild>/<channel>[/<message>]``)."""
    gid = str(guild_id or "").strip()
    cid = str(channel_id or "").strip()
    if not (_is_snowflake(gid) and _is_snowflake(cid)):
        return ""
    mid = str(message_id or "").strip()
    if _is_snowflake(mid):
        return f"https://discord.com/channels/{gid}/{cid}/{mid}"
    return f"https://discord.com/channels/{gid}/{cid}"


def truncate_source_title(
    text: object,
    *,
    fallback: str = "",
    limit: int = _MAX_SOURCE_TITLE_CHARS,
) -> str:
    """Normalize and truncate triggering text to ~80 chars for ``agent.source.title``."""
    raw = str(text or "")
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        cleaned = " ".join(str(fallback or "").split()).strip()
    if not cleaned:
        return ""
    max_len = max(10, int(limit))
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def normalize_model_name(model: object) -> str:
    """Canonicalize model IDs for consistent Lens grouping (e.g. ``anthropic/claude-opus-5-5``)."""
    raw = str(model or "").strip()
    if not raw:
        return ""
    if raw.lower().startswith("litellm/"):
        raw = raw[len("litellm/"):].strip()
    if "/" in raw:
        provider, rest = raw.split("/", 1)
        provider = provider.strip().lower()
        rest = _MODEL_DATE_SUFFIX_RE.sub("", rest.strip())
        return f"{provider}/{rest}" if provider and rest else raw
    base = _MODEL_DATE_SUFFIX_RE.sub("", raw)
    low = base.lower()
    if low.startswith("claude-"):
        return f"anthropic/{base}"
    if low.startswith(("gpt-", "o1-", "o3-", "o4-")):
        return f"openai/{base}"
    if low.startswith("gemini-"):
        return f"gemini/{base}"
    return base


def make_run_session_id(prefix: str, *parts: object) -> str:
    """Build a unique per-run session ID so each execution maps to one Lens trace."""
    cleaned = [str(p).strip() for p in (prefix, *parts) if p is not None and str(p).strip()]
    base = ":".join(cleaned) if cleaned else "run"
    return f"{base}:{uuid.uuid4().hex[:8]}"


def engagement_source_url(config: object, *, channel_id: object = None) -> str:
    """Build a consistent ``agent.source.url`` for engagement agent roots."""
    guild_id = getattr(config, "discord_guild_id", None)
    target_channel = (
        channel_id
        or getattr(config, "role_announcements_channel_id", None)
        or getattr(config, "announcements_channel_id", None)
        or getattr(config, "contributions_channel_id", None)
    )
    url = discord_source_url(guild_id, target_channel)
    if url:
        return url
    repo = str(getattr(config, "github_repository", "") or "").strip()
    if repo and "/" in repo:
        return f"https://github.com/{repo}"
    return ""


def current_agent_name() -> str | None:
    """Return the active top-level agent name in the current context, if any."""
    return _ACTIVE_AGENT.get()


def current_agent_span() -> _SpanHandle:
    """Return the active top-level AGENT span handle, or a no-op handle."""
    handle = _ACTIVE_AGENT_SPAN_HANDLE.get()
    return handle if handle is not None else _NOOP_SPAN


def current_span() -> _SpanHandle:
    """Return the innermost active span handle, or a no-op handle when tracing is off."""
    handle = _ACTIVE_SPAN_HANDLE.get()
    return handle if handle is not None else _NOOP_SPAN


def current_session_id() -> str:
    """Return the active agent's ``session.id`` in the current context, or ``""``."""
    sid = _ACTIVE_SESSION_ID.get()
    if sid:
        return sid
    agent_handle = _ACTIVE_AGENT_SPAN_HANDLE.get()
    if agent_handle is not None and agent_handle.session_id:
        return agent_handle.session_id
    handle = _ACTIVE_SPAN_HANDLE.get()
    if handle is not None and handle.session_id:
        return handle.session_id
    return ""


def current_user_id() -> str:
    """Return the active root ``user.id`` in the current context, or ``""``."""
    return _ACTIVE_USER_ID.get()


def lens_config(env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """Return ``(LENS_URL, LENS_TRACING_KEY)`` stripped from ``env`` (or ``os.environ``)."""
    source = os.environ if env is None else env
    url = (source.get("LENS_URL") or "").strip()
    key = (source.get("LENS_TRACING_KEY") or "").strip()
    return url, key


def lens_tracing_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when both ``LENS_URL`` and ``LENS_TRACING_KEY`` are non-empty."""
    url, key = lens_config(env)
    return bool(url and key)


def _safe_endpoint_for_log(endpoint: str) -> str:
    try:
        parsed = urlsplit(endpoint)
    except ValueError:
        return "<configured>"
    if not parsed.scheme or not parsed.netloc:
        return endpoint
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _litellm_supports_native_lens(litellm_mod) -> bool:
    """Return True when the loaded ``litellm`` module exposes ``trace_agent`` and ``"lens"``."""
    if not callable(getattr(litellm_mod, "trace_agent", None)):
        return False
    known = getattr(litellm_mod, "_known_custom_logger_compatible_callbacks", None)
    if known is not None and "lens" not in known:
        return False
    return True


def _resolve_lens_logger():
    """Return the cached LiteLLM ``LensLogger`` instance if initialized, else ``None``."""
    if not _native_lens_enabled:
        return None
    logging_mod = sys.modules.get("litellm.litellm_core_utils.litellm_logging")
    if logging_mod is not None:
        getter = getattr(logging_mod, "get_custom_logger_compatible_class", None)
        if callable(getter):
            try:
                logger = getter("lens")
                if logger is not None:
                    return logger
            except Exception:
                logging.warning("Could not resolve cached LiteLLM Lens logger", exc_info=True)
    litellm_mod = sys.modules.get("litellm")
    callbacks = getattr(litellm_mod, "callbacks", None) if litellm_mod is not None else None
    if isinstance(callbacks, (list, tuple)):
        for cb in callbacks:
            if getattr(cb, "callback_name", None) == "lens" and hasattr(cb, "_tracer_provider"):
                return cb
    return None


def _active_tracer_provider():
    if _tracer_provider is not None:
        return _tracer_provider
    logger = _resolve_lens_logger()
    if logger is not None:
        return getattr(logger, "_tracer_provider", None)
    return None


def _span_trace_id(span) -> int | None:
    if span is None:
        return None
    get_ctx = getattr(span, "get_span_context", None)
    if not callable(get_ctx):
        return None
    try:
        span_ctx = get_ctx()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    if span_ctx is None:
        return None
    if hasattr(span_ctx, "is_valid") and not span_ctx.is_valid:
        return None
    trace_id = getattr(span_ctx, "trace_id", None)
    return int(trace_id) if isinstance(trace_id, int) and trace_id > 0 else None


def _span_session_id(span) -> str:
    if span is None:
        return ""
    for attr_name in ("attributes", "_attributes"):
        attrs = getattr(span, attr_name, None)
        if isinstance(attrs, Mapping):
            raw = attrs.get(OPENINFERENCE_SESSION_ID_ATTR)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return ""


def _register_trace_session(span, session_id: str) -> None:
    sid = (session_id or "").strip()
    if not sid:
        return
    trace_id = _span_trace_id(span)
    if trace_id is None:
        return
    with _trace_sessions_lock:
        _trace_sessions[trace_id] = sid
        _trace_sessions.move_to_end(trace_id)
        while len(_trace_sessions) > _MAX_TRACE_SESSIONS:
            _trace_sessions.popitem(last=False)


def _lookup_trace_session(trace_id: int | None) -> str:
    if trace_id is None:
        return ""
    with _trace_sessions_lock:
        return _trace_sessions.get(trace_id, "")


def _extract_parent_span(parent_context):
    if parent_context is None:
        return None
    otel_trace = sys.modules.get("opentelemetry.trace")
    if otel_trace is not None:
        get_current_span = getattr(otel_trace, "get_current_span", None)
        if callable(get_current_span):
            try:
                parent_span = get_current_span(parent_context)
                if _is_valid_otel_span(parent_span):
                    return parent_span
            except TypeError:
                pass
            except (AttributeError, RuntimeError, ValueError):
                logging.debug("Failed to extract parent span from OTel context", exc_info=True)
    if isinstance(parent_context, Mapping):
        candidate = parent_context.get("span")
        if _is_valid_otel_span(candidate):
            return candidate
    return None


def _propagate_session_id_on_start(span, parent_context=None) -> None:
    """Propagate the trace's ``session.id`` onto every child span before export.

    Lens derives ``TraceId`` from ``session.id`` when present and keeps the raw OTel
    ``trace_id`` when absent. LiteLLM's ``LensLogger`` creates ``litellm_request`` and
    ``raw_gen_ai_request`` spans without setting ``session.id``, which splits LLM spans
    out of their parent agent trace in Lens even when ``litellm_parent_otel_span`` gives
    them the matching OTel ``trace_id`` and ``parent_span_id``.
    """
    if span is None:
        return
    existing_sid = _span_session_id(span)
    if existing_sid:
        _register_trace_session(span, existing_sid)
        return

    trace_id = _span_trace_id(span)
    sid = _lookup_trace_session(trace_id)
    if not sid and parent_context is not None:
        parent_span = _extract_parent_span(parent_context)
        if parent_span is not None:
            sid = _span_session_id(parent_span) or _lookup_trace_session(_span_trace_id(parent_span))
            if sid and trace_id is not None:
                _register_trace_session(span, sid)
    if not sid:
        return

    set_attr = getattr(span, "set_attribute", None)
    if callable(set_attr):
        try:
            set_attr(OPENINFERENCE_SESSION_ID_ATTR, sid)
        except Exception:
            logging.debug("Failed to propagate session.id onto span", exc_info=True)


def _make_session_span_processor():
    sdk_trace = sys.modules.get("opentelemetry.sdk.trace")
    base_cls = getattr(sdk_trace, "SpanProcessor", object) if sdk_trace is not None else object
    if not isinstance(base_cls, type):
        base_cls = object

    class _SessionInheritanceSpanProcessor(base_cls):  # type: ignore[misc,valid-type]
        def on_start(self, span, parent_context=None) -> None:
            _propagate_session_id_on_start(span, parent_context)

        def on_end(self, span) -> None:
            return None

        def shutdown(self) -> None:
            return None

        def force_flush(self, timeout_millis: int = _AGENT_FLUSH_TIMEOUT_MS) -> bool:
            return True

    return _SessionInheritanceSpanProcessor()


def _ensure_session_span_processor(provider=None) -> bool:
    """Attach the session-inheritance SpanProcessor at most once per TracerProvider."""
    target = provider if provider is not None else _active_tracer_provider()
    if target is None:
        return False
    add_proc = getattr(target, "add_span_processor", None)
    if not callable(add_proc):
        return False
    with _trace_sessions_lock:
        try:
            if target in _session_processor_providers:
                return True
        except TypeError:
            if getattr(target, "_aria_session_processor_installed", False):
                return True
        processor = _make_session_span_processor()
        try:
            add_proc(processor)
        except Exception:
            logging.warning("Could not attach session-inheritance SpanProcessor", exc_info=True)
            return False
        try:
            _session_processor_providers.add(target)
        except TypeError:
            try:
                target._aria_session_processor_installed = True
            except (AttributeError, TypeError):
                pass
        return True


def flush_tracing(timeout_millis: int = _AGENT_FLUSH_TIMEOUT_MS) -> bool:
    """Flush buffered spans on the active test or Lens TracerProvider."""
    provider = _active_tracer_provider()
    if provider is None:
        return False
    force_flush = getattr(provider, "force_flush", None)
    if not callable(force_flush):
        return False
    try:
        try:
            result = force_flush(timeout_millis=timeout_millis)
        except TypeError:
            result = force_flush()
        ok = True if result is None else bool(result)
        if not ok:
            logging.warning("Tracing force_flush returned False (timeout_millis=%s)", timeout_millis)
        return ok
    except Exception:
        logging.warning("Tracing force_flush failed", exc_info=True)
        return False


def shutdown_tracing() -> None:
    """Flush and shut down the active TracerProvider, if tracing was configured."""
    global _configured, _native_lens_enabled, _tracer_provider, _tracer
    provider = _active_tracer_provider()
    with _guard:
        _configured = False
        _native_lens_enabled = False
        _tracer_provider = None
        _tracer = None
    if provider is None:
        return
    force_flush = getattr(provider, "force_flush", None)
    if callable(force_flush):
        try:
            force_flush()
        except Exception:
            logging.warning("Tracing force_flush during shutdown failed", exc_info=True)
    shutdown = getattr(provider, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            logging.warning("Tracing provider shutdown failed", exc_info=True)


def _reset_tracing_state() -> None:
    """Reset module-level tracing state (intended for unit tests)."""
    global _configured, _native_lens_enabled, _tracer_provider, _tracer
    with _guard:
        _configured = False
        _native_lens_enabled = False
        _tracer_provider = None
        _tracer = None
    with _trace_sessions_lock:
        _trace_sessions.clear()
        _session_processor_providers.clear()


def get_tracer():
    """Return the active OTel tracer when tracing is configured, else ``None``."""
    if _tracer is not None:
        return _tracer
    if not _native_lens_enabled:
        return None
    logger = _resolve_lens_logger()
    if logger is not None:
        tracer = getattr(logger, "tracer", None)
        if tracer is not None:
            return tracer
    agent_tracing_mod = sys.modules.get("litellm.integrations.agent_tracing")
    if agent_tracing_mod is not None:
        getter = getattr(agent_tracing_mod, "_get_agent_tracer", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                logging.warning("Could not resolve LiteLLM agent tracer", exc_info=True)
    return None


def install_tracer_provider(provider) -> None:
    """Install a custom TracerProvider (e.g. with an in-memory span recorder in tests)."""
    global _configured, _native_lens_enabled, _tracer_provider, _tracer
    with _guard:
        _tracer_provider = provider
        _tracer = provider.get_tracer("contributor_bot")
        _native_lens_enabled = False
        _configured = True
    _ensure_session_span_processor(provider)


def disable_openai_agents_tracing() -> bool:
    """Unconditionally disable OpenAI Agents SDK trace export (we trace via Lens only).

    Imports ``agents`` lazily so stdlib-only tests and environments without the
    SDK do not fail. Returns True if ``agents.set_tracing_disabled(True)`` ran.
    """
    try:
        import agents
    except ImportError:
        return False
    set_disabled = getattr(agents, "set_tracing_disabled", None)
    if callable(set_disabled):
        set_disabled(True)
        return True
    return False


def configure_litellm_tracing(env: Mapping[str, str] | None = None) -> bool:
    """Enable LiteLLM's native Lens callback iff ``LENS_URL`` and ``LENS_TRACING_KEY`` are set.

    Always disables OpenAI Agents SDK tracing when the ``agents`` package is
    installed (tracing goes to Lens only, never OpenAI). No-op for LiteLLM Lens
    callback (does not import ``litellm`` or ``opentelemetry``) when either env
    var is unset or blank. Guards missing ``litellm`` or missing native Lens
    symbols so the bot starts cleanly even on older ``litellm`` builds. Idempotent.
    """
    global _configured, _native_lens_enabled, _atexit_registered

    disable_openai_agents_tracing()

    url, key = lens_config(env)
    if not (url and key):
        return False

    with _guard:
        if _configured:
            return True
        try:
            import litellm
        except ImportError as error:
            logging.warning(
                "LENS_URL and LENS_TRACING_KEY are set, but litellm is not installed (%s); tracing disabled",
                error,
            )
            return False

        if not _litellm_supports_native_lens(litellm):
            logging.warning(
                "LENS_URL and LENS_TRACING_KEY are set, but installed litellm lacks native "
                "'lens' callback / trace_agent support; tracing disabled"
            )
            return False

        if env is None:
            os.environ.setdefault("OTEL_SERVICE_NAME", _DEFAULT_SERVICE_NAME)
            os.environ.setdefault("OTEL_ATTRIBUTE_COUNT_LIMIT", "512")

        existing = getattr(litellm, "callbacks", None)
        if not existing:
            litellm.callbacks = ["lens"]
        elif isinstance(existing, list):
            if "lens" not in existing:
                litellm.callbacks = [*existing, "lens"]
        else:
            callbacks_list = list(existing)
            if "lens" not in callbacks_list:
                callbacks_list.append("lens")
            litellm.callbacks = callbacks_list

        _native_lens_enabled = True
        _configured = True
        if not _atexit_registered:
            atexit.register(shutdown_tracing)
            _atexit_registered = True

        source = os.environ if env is None else env
        service_name = (
            (source.get("OTEL_SERVICE_NAME") or _DEFAULT_SERVICE_NAME).strip()
            or _DEFAULT_SERVICE_NAME
        )
        logging.info(
            "LiteLLM native Lens tracing enabled (service=%s, endpoint=%s)",
            service_name,
            _safe_endpoint_for_log(url),
        )
    _ensure_session_span_processor()
    return True


def _serialize_span_value(value: object) -> tuple[str, str]:
    """Serialize an input/output value to ``(text, mime_type)`` bounded in size."""
    if isinstance(value, str):
        return value[:_MAX_SPAN_VALUE_CHARS], "text/plain"
    if isinstance(value, (dict, list, tuple)):
        try:
            encoded = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            encoded = str(value)
        return encoded[:_MAX_SPAN_VALUE_CHARS], "application/json"
    return str(value)[:_MAX_SPAN_VALUE_CHARS], "text/plain"


def _set_safe_attribute(span, key: str, value: object) -> None:
    if span is None or value is None:
        return
    if isinstance(value, (bool, int, float)):
        span.set_attribute(key, value)
    elif isinstance(value, str):
        if value:
            span.set_attribute(key, value[:_MAX_SPAN_VALUE_CHARS])
    elif isinstance(value, (dict, list, tuple)):
        try:
            encoded = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            encoded = str(value)
        span.set_attribute(key, encoded[:_MAX_SPAN_VALUE_CHARS])
    else:
        text = str(value).strip()
        if text:
            span.set_attribute(key, text[:_MAX_SPAN_VALUE_CHARS])


def _sanitize_event_attributes(attributes: Mapping[str, object] | None) -> dict[str, object]:
    if not attributes:
        return {}
    clean: dict[str, object] = {}
    for raw_key, value in attributes.items():
        if value is None:
            continue
        key = str(raw_key)
        if isinstance(value, (bool, int, float)):
            clean[key] = value
        elif isinstance(value, str):
            if value:
                clean[key] = value[:_MAX_SPAN_VALUE_CHARS]
        elif isinstance(value, (dict, list, tuple)):
            try:
                encoded = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                encoded = str(value)
            clean[key] = encoded[:_MAX_SPAN_VALUE_CHARS]
        else:
            text = str(value).strip()
            if text:
                clean[key] = text[:_MAX_SPAN_VALUE_CHARS]
    return clean


class _SpanHandle:
    """Thin wrapper over an active OTel span (or no-op when tracing is off)."""

    __slots__ = ("_span", "session_id")

    def __init__(self, span=None, session_id: str = "") -> None:
        self._span = span
        self.session_id = session_id

    @property
    def active(self) -> bool:
        return self._span is not None

    @property
    def raw_span(self):
        return self._span

    def set_attribute(self, key: str, value: object) -> None:
        _set_safe_attribute(self._span, key, value)

    def set_attributes(self, attributes: Mapping[str, object] | None) -> None:
        if self._span is None or not attributes:
            return
        for key, value in attributes.items():
            if isinstance(value, (dict, list, tuple)):
                try:
                    encoded = json.dumps(value, ensure_ascii=False, default=str)
                except (TypeError, ValueError):
                    encoded = str(value)
                _set_safe_attribute(self._span, str(key), encoded)
            else:
                _set_safe_attribute(self._span, str(key), value)

    def add_event(self, name: str, attributes: Mapping[str, object] | None = None) -> None:
        if self._span is None or not name:
            return
        add_event_fn = getattr(self._span, "add_event", None)
        if not callable(add_event_fn):
            return
        clean = _sanitize_event_attributes(attributes)
        try:
            add_event_fn(str(name), attributes=clean)
        except TypeError:
            try:
                add_event_fn(str(name), clean)
            except Exception:
                pass
        except Exception:
            pass

    def set_input(self, value: object) -> None:
        if self._span is None or value is None:
            return
        text, mime = _serialize_span_value(value)
        if text:
            self._span.set_attribute(OPENINFERENCE_INPUT_VALUE_ATTR, text)
            self._span.set_attribute(OPENINFERENCE_INPUT_MIME_ATTR, mime)

    def set_output(self, value: object) -> None:
        if self._span is None or value is None:
            return
        text, mime = _serialize_span_value(value)
        if text:
            self._span.set_attribute(OPENINFERENCE_OUTPUT_VALUE_ATTR, text)
            self._span.set_attribute(OPENINFERENCE_OUTPUT_MIME_ATTR, mime)


_NOOP_SPAN = _SpanHandle(None, "")


def record_span_event(name: str, attributes: Mapping[str, object] | None = None) -> None:
    """Attach a structured event to the innermost active span (no-op when tracing is off)."""
    handle = _ACTIVE_SPAN_HANDLE.get()
    if handle is not None and handle.active:
        handle.add_event(name, attributes)


def log_decision(
    event_name: str,
    message: str,
    *args,
    attributes: Mapping[str, object] | None = None,
    level: int = logging.INFO,
) -> None:
    """Log a decision AND mirror it onto the active span (log -> span parity)."""
    logging.log(level, message, *args)
    handle = _ACTIVE_SPAN_HANDLE.get()
    if handle is None or not handle.active:
        return
    try:
        rendered = (message % args) if args else message
    except Exception:
        rendered = message
    payload: dict[str, object] = {
        "log.level": logging.getLevelName(level),
        "log.message": rendered[:_MAX_SPAN_VALUE_CHARS],
    }
    if attributes:
        payload.update(attributes)
    handle.add_event(event_name, payload)


def _clean_tags(tags: Sequence[str] | None) -> list[str]:
    if not tags:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        text = str(raw or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text[:120])
    return out


def _set_span_status(span, *, ok: bool, description: str = "") -> None:
    set_status = getattr(span, "set_status", None)
    if not callable(set_status):
        return
    try:
        from opentelemetry.trace import Status, StatusCode
        code = StatusCode.OK if ok else StatusCode.ERROR
        set_status(Status(code, description[:500] if not ok and description else None))
    except Exception:
        pass


def _ensure_tracing_ready() -> bool:
    if _tracer is not None or _native_lens_enabled:
        return True
    if not lens_tracing_enabled():
        return False
    return configure_litellm_tracing()


def _resolve_tracer():
    if _tracer is not None:
        return _tracer
    if not _ensure_tracing_ready():
        return None
    return get_tracer()


def _resolve_trace_agent():
    """Return ``litellm.trace_agent`` when native Lens tracing is enabled, else ``None``."""
    if not _native_lens_enabled:
        return None
    litellm_mod = sys.modules.get("litellm")
    if litellm_mod is None:
        return None
    trace_agent_fn = getattr(litellm_mod, "trace_agent", None)
    return trace_agent_fn if callable(trace_agent_fn) else None


@contextmanager
def child_span(
    name: str,
    *,
    kind: str = OPENINFERENCE_SPAN_KIND_CHAIN,
    input_value: object = None,
    attributes: Mapping[str, object] | None = None,
) -> Iterator[_SpanHandle]:
    """Open a child span (``CHAIN``, ``TOOL``, ``RETRIEVER``) on the active tracer.

    Completely a zero-import no-op when tracing is not configured.
    """
    tracer = _resolve_tracer()
    if tracer is None:
        yield _NOOP_SPAN
        return

    span_name = (name or "step").strip() or "step"
    span_kind = (kind or OPENINFERENCE_SPAN_KIND_CHAIN).strip() or OPENINFERENCE_SPAN_KIND_CHAIN
    active_sid = current_session_id()
    with tracer.start_as_current_span(span_name) as span:
        handle = _SpanHandle(span, active_sid)
        handle_token = _ACTIVE_SPAN_HANDLE.set(handle)
        span.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, span_kind)
        if active_sid:
            _ensure_session_span_processor()
            _register_trace_session(span, active_sid)
            span.set_attribute(OPENINFERENCE_SESSION_ID_ATTR, active_sid)
        if input_value is not None:
            handle.set_input(input_value)
        if attributes:
            handle.set_attributes(attributes)
        try:
            yield handle
        except BaseException as exc:
            if isinstance(exc, Exception):
                record_exc = getattr(span, "record_exception", None)
                if callable(record_exc):
                    try:
                        record_exc(exc)
                    except Exception:
                        pass
            _set_span_status(span, ok=False, description=str(exc) or type(exc).__name__)
            raise
        else:
            _set_span_status(span, ok=True)
        finally:
            _ACTIVE_SPAN_HANDLE.reset(handle_token)


@contextmanager
def tool_span(
    name: str,
    *,
    input_value: object = None,
    attributes: Mapping[str, object] | None = None,
) -> Iterator[_SpanHandle]:
    """Open an OpenInference ``TOOL`` child span for a tool invocation."""
    merged: dict[str, object] = {OPENINFERENCE_TOOL_NAME_ATTR: (name or "tool").strip() or "tool"}
    if attributes:
        merged.update(attributes)
    with child_span(
        name,
        kind=OPENINFERENCE_SPAN_KIND_TOOL,
        input_value=input_value,
        attributes=merged,
    ) as handle:
        yield handle


@contextmanager
def llm_span(
    name: str,
    *,
    model: str | None = None,
    input_value: object = None,
    attributes: Mapping[str, object] | None = None,
) -> Iterator[_SpanHandle]:
    """Open an OpenInference ``LLM`` child span."""
    merged: dict[str, object] = {}
    if model:
        norm = normalize_model_name(model)
        if norm:
            merged[OPENINFERENCE_LLM_MODEL_ATTR] = norm
    if attributes:
        merged.update(attributes)
    with child_span(
        name,
        kind=OPENINFERENCE_SPAN_KIND_LLM,
        input_value=input_value,
        attributes=merged,
    ) as handle:
        yield handle


def _stamp_agent_attributes(
    span,
    handle: _SpanHandle,
    *,
    agent_name: str,
    session_id: str,
    user_id: str,
    metadata: Mapping[str, object] | None,
    tags: Sequence[str] | None,
    source_type: str | None,
    source_url: str | None,
    source_title: str | None,
    input_value: object,
    attributes: Mapping[str, object] | None,
) -> None:
    span.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, OPENINFERENCE_SPAN_KIND_AGENT)
    span.set_attribute(OPENINFERENCE_AGENT_NAME_ATTR, agent_name)
    span.set_attribute(GEN_AI_AGENT_NAME_ATTR, agent_name)
    span.set_attribute(OPENINFERENCE_SESSION_ID_ATTR, session_id)
    if user_id:
        _set_safe_attribute(span, OPENINFERENCE_USER_ID_ATTR, user_id)
    if metadata:
        _set_safe_attribute(span, OPENINFERENCE_METADATA_ATTR, dict(metadata))
    clean_tags = _clean_tags(tags)
    if clean_tags:
        span.set_attribute(OPENINFERENCE_TAGS_ATTR, clean_tags)
    if source_type:
        _set_safe_attribute(span, AGENT_SOURCE_TYPE_ATTR, str(source_type).strip())
    if source_url and str(source_url).strip().startswith("https://"):
        _set_safe_attribute(span, AGENT_SOURCE_URL_ATTR, str(source_url).strip())
    if source_title:
        clean_title = truncate_source_title(source_title)
        if clean_title:
            _set_safe_attribute(span, AGENT_SOURCE_TITLE_ATTR, clean_title)
    if input_value is not None:
        handle.set_input(input_value)
    if attributes:
        handle.set_attributes(attributes)


@contextmanager
def agent_span(
    name: str,
    *,
    session_id: str | None = None,
    input_value: object = None,
    attributes: Mapping[str, object] | None = None,
    source_type: str | None = "discord",
    source_url: str | None = None,
    source_title: str | None = None,
    user_id: str | None = None,
    metadata: Mapping[str, object] | None = None,
    tags: Sequence[str] | None = None,
) -> Iterator[_SpanHandle]:
    """Wrap one unit of work in ``litellm.trace_agent(name)`` (or the test provider).

    Completely a zero-import no-op when tracing is not configured.
    When called while already inside an active agent span, opens a ``CHAIN``
    child span so each PR review / support reply / engagement run stays one trace.
    """
    if not _ensure_tracing_ready():
        yield _NOOP_SPAN
        return

    agent_name = (name or "bot").strip() or "bot"
    if _ACTIVE_AGENT.get() is not None:
        with child_span(
            agent_name,
            kind=OPENINFERENCE_SPAN_KIND_CHAIN,
            input_value=input_value,
            attributes=attributes,
        ) as handle:
            yield handle
        return

    use_native = _tracer is None
    if use_native:
        trace_agent_fn = _resolve_trace_agent()
        if trace_agent_fn is None:
            yield _NOOP_SPAN
            return
        root_cm = trace_agent_fn(agent_name)
    else:
        root_cm = _tracer.start_as_current_span(agent_name)

    sid = (
        (str(session_id).strip() if session_id is not None else "")
        or f"{agent_name}:{uuid.uuid4().hex[:12]}"
    )
    clean_uid = str(user_id or "").strip()
    token = _ACTIVE_AGENT.set(agent_name)
    sid_token = _ACTIVE_SESSION_ID.set(sid)
    uid_token = _ACTIVE_USER_ID.set(clean_uid)
    try:
        with root_cm as span:
            _ensure_session_span_processor()
            _register_trace_session(span, sid)
            _record_captured_trace_id(span)
            handle = _SpanHandle(span, sid)
            agent_handle_token = _ACTIVE_AGENT_SPAN_HANDLE.set(handle)
            handle_token = _ACTIVE_SPAN_HANDLE.set(handle)
            try:
                _stamp_agent_attributes(
                    span,
                    handle,
                    agent_name=agent_name,
                    session_id=sid,
                    user_id=clean_uid,
                    metadata=metadata,
                    tags=tags,
                    source_type=source_type,
                    source_url=source_url,
                    source_title=source_title,
                    input_value=input_value,
                    attributes=attributes,
                )
                try:
                    yield handle
                except BaseException as exc:
                    if not use_native:
                        if isinstance(exc, Exception):
                            record_exc = getattr(span, "record_exception", None)
                            if callable(record_exc):
                                try:
                                    record_exc(exc)
                                except Exception:
                                    pass
                        _set_span_status(span, ok=False, description=str(exc) or type(exc).__name__)
                    raise
                else:
                    _set_span_status(span, ok=True)
            finally:
                _ACTIVE_SPAN_HANDLE.reset(handle_token)
                _ACTIVE_AGENT_SPAN_HANDLE.reset(agent_handle_token)
    finally:
        _ACTIVE_USER_ID.reset(uid_token)
        _ACTIVE_SESSION_ID.reset(sid_token)
        _ACTIVE_AGENT.reset(token)
        if not flush_tracing(_AGENT_FLUSH_TIMEOUT_MS):
            flush_tracing(_AGENT_FLUSH_TIMEOUT_MS)


def submit_with_context(pool, fn, *args, **kwargs):
    """Submit ``fn`` to a ThreadPoolExecutor while preserving OTel and contextvar state."""
    ctx = contextvars.copy_context()
    otel_ctx = capture_otel_context()

    def _run_with_otel(*run_args, **run_kwargs):
        with ensure_otel_context(otel_ctx, force=True):
            return fn(*run_args, **run_kwargs)

    return pool.submit(ctx.run, _run_with_otel, *args, **kwargs)


def capture_otel_context():
    """Capture the current OpenTelemetry context if opentelemetry is active, else None."""
    otel_ctx = sys.modules.get("opentelemetry.context")
    if otel_ctx is None:
        return None
    get_current = getattr(otel_ctx, "get_current", None)
    return get_current() if callable(get_current) else None


def _is_valid_otel_span(span) -> bool:
    if span is None:
        return False
    get_ctx = getattr(span, "get_span_context", None)
    if callable(get_ctx):
        try:
            span_ctx = get_ctx()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logging.debug("Failed to inspect OTel span context", exc_info=True)
            return False
        if span_ctx is None:
            return False
        if hasattr(span_ctx, "is_valid"):
            return bool(span_ctx.is_valid)
        if hasattr(span_ctx, "trace_id"):
            return bool(span_ctx.trace_id)
    return True


def current_otel_span():
    """Return the active raw OTel span (or active span handle's underlying span), else None."""
    otel_trace = sys.modules.get("opentelemetry.trace")
    if otel_trace is not None:
        get_current_span = getattr(otel_trace, "get_current_span", None)
        if callable(get_current_span):
            try:
                cur_span = get_current_span()
                if _is_valid_otel_span(cur_span):
                    return cur_span
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logging.debug("Failed to read current OTel span", exc_info=True)
    for handle_var in (_ACTIVE_SPAN_HANDLE, _ACTIVE_AGENT_SPAN_HANDLE):
        handle = handle_var.get()
        if handle is not None and _is_valid_otel_span(handle.raw_span):
            return handle.raw_span
    return None


def current_trace_context() -> tuple[str, str]:
    """Return ``(trace_id_hex, span_id_hex)`` for the active OTel span, or ``("", "")``."""
    span = current_otel_span()
    if span is None:
        return "", ""
    get_ctx = getattr(span, "get_span_context", None)
    if not callable(get_ctx):
        return "", ""
    try:
        span_ctx = get_ctx()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return "", ""
    if span_ctx is None:
        return "", ""
    if hasattr(span_ctx, "is_valid") and not span_ctx.is_valid:
        return "", ""
    raw_trace_id = getattr(span_ctx, "trace_id", None)
    raw_span_id = getattr(span_ctx, "span_id", None)
    trace_hex = (
        f"{raw_trace_id:032x}"
        if isinstance(raw_trace_id, int) and not isinstance(raw_trace_id, bool) and raw_trace_id > 0
        else ""
    )
    span_hex = (
        f"{raw_span_id:016x}"
        if isinstance(raw_span_id, int) and not isinstance(raw_span_id, bool) and raw_span_id > 0
        else ""
    )
    return trace_hex, span_hex


def _record_captured_trace_id(span) -> None:
    sink = _CAPTURED_TRACE_IDS.get()
    if sink is None:
        return
    tid = _span_trace_id(span)
    if tid is not None:
        trace_hex = f"{tid:032x}"
        if trace_hex not in sink:
            sink.append(trace_hex)


@contextmanager
def capture_trace_id(*, fresh: bool = False) -> Iterator[list[str]]:
    """Capture 32-char hex OTel trace IDs started within this block (e.g. for Lens eval responses).

    When ``fresh=True``, ignore any ambient trace context so each request records
    only the trace ID(s) created inside this block.
    """
    captured: list[str] = []
    if not fresh:
        existing_trace_id, _ = current_trace_context()
        if existing_trace_id:
            captured.append(existing_trace_id)
    token = _CAPTURED_TRACE_IDS.set(captured)
    try:
        yield captured
    finally:
        _CAPTURED_TRACE_IDS.reset(token)


@contextmanager
def ensure_otel_context(captured_context, *, force: bool = False) -> Iterator[None]:
    """Attach ``captured_context`` if the current thread/task lost its active OTel span (or when ``force`` is True)."""
    if captured_context is None:
        yield
        return
    otel_ctx = sys.modules.get("opentelemetry.context")
    otel_trace = sys.modules.get("opentelemetry.trace")
    if otel_ctx is None:
        yield
        return
    if not force:
        already_active = False
        if otel_trace is not None:
            try:
                cur_span = otel_trace.get_current_span()
                span_ctx = cur_span.get_span_context() if cur_span is not None else None
                already_active = bool(span_ctx is not None and getattr(span_ctx, "is_valid", False))
            except Exception:
                already_active = False
        if already_active:
            yield
            return
    token = otel_ctx.attach(captured_context)
    try:
        yield
    finally:
        try:
            otel_ctx.detach(token)
        except ValueError:
            logging.debug("Skipping OTel context detach after context switch", exc_info=True)


@contextmanager
def detached_trace_context() -> Iterator[None]:
    """Run inside a clean trace context detached from any parent/ended agent span."""
    agent_tok = _ACTIVE_AGENT.set(None)
    agent_handle_tok = _ACTIVE_AGENT_SPAN_HANDLE.set(None)
    span_handle_tok = _ACTIVE_SPAN_HANDLE.set(None)
    sid_tok = _ACTIVE_SESSION_ID.set("")
    uid_tok = _ACTIVE_USER_ID.set("")
    litellm_scope_var = None
    litellm_scope_tok = None
    agent_tracing_mod = sys.modules.get("litellm.integrations.agent_tracing")
    if agent_tracing_mod is not None:
        scope_var = getattr(agent_tracing_mod, "_agent_scope", None)
        if isinstance(scope_var, contextvars.ContextVar):
            litellm_scope_var = scope_var
            litellm_scope_tok = scope_var.set(False)
    otel_ctx = sys.modules.get("opentelemetry.context")
    otel_tok = None
    if otel_ctx is not None:
        context_cls = getattr(otel_ctx, "Context", None)
        if callable(context_cls):
            otel_tok = otel_ctx.attach(context_cls())
    try:
        yield
    finally:
        if otel_ctx is not None and otel_tok is not None:
            otel_ctx.detach(otel_tok)
        if litellm_scope_var is not None and litellm_scope_tok is not None:
            litellm_scope_var.reset(litellm_scope_tok)
        _ACTIVE_USER_ID.reset(uid_tok)
        _ACTIVE_SESSION_ID.reset(sid_tok)
        _ACTIVE_SPAN_HANDLE.reset(span_handle_tok)
        _ACTIVE_AGENT_SPAN_HANDLE.reset(agent_handle_tok)
        _ACTIVE_AGENT.reset(agent_tok)


def build_trace_metadata(
    agent: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: Sequence[str] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build LiteLLM ``metadata`` dict for grouping traces by agent and session."""
    feature = (agent or current_agent_name() or "bot").strip() or "bot"
    sid = (
        (str(session_id).strip() if session_id is not None else "")
        or current_session_id()
        or f"{feature}:{uuid.uuid4().hex[:12]}"
    )
    uid = (str(user_id).strip() if user_id is not None else "") or current_user_id()
    requester: dict[str, str] = {
        "agent_name": feature,
        "session_id": sid,
    }
    if uid:
        requester["user_id"] = uid
    if extra:
        for key, value in extra.items():
            if value is None:
                continue
            text = str(value).strip()
            if text:
                requester[str(key)] = text
    all_tags = _clean_tags([feature, *(tags or ())])
    meta: dict[str, object] = {
        "generation_name": feature,
        "agent_name": feature,
        "session_id": sid,
        "tags": all_tags,
        "requester_metadata": requester,
    }
    if uid:
        meta["trace_user_id"] = uid
    return meta


def build_sdk_trace_metadata(
    agent: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Flat string-only metadata dict for OpenAI Agents SDK ``ModelSettings.metadata``."""
    feature = (agent or current_agent_name() or "bot").strip() or "bot"
    sid = (
        (str(session_id).strip() if session_id is not None else "")
        or current_session_id()
        or f"{feature}:{uuid.uuid4().hex[:12]}"
    )
    uid = (str(user_id).strip() if user_id is not None else "") or current_user_id()
    metadata: dict[str, str] = {
        "generation_name": feature,
        "agent_name": feature,
        "session_id": sid,
    }
    if uid:
        metadata["user_id"] = uid
    if extra:
        for key, value in extra.items():
            if value is None:
                continue
            text = str(value).strip()
            if text:
                metadata[str(key)] = text
    return metadata


def _to_non_recording_span(span):
    """Wrap ``span``'s ``SpanContext`` in a lock-free ``NonRecordingSpan`` when OTel is loaded.

    Live OTel SDK spans hold a ``threading.Lock`` and fail ``copy.deepcopy`` /
    ``dataclasses.asdict(ModelSettings)`` in ``openai-agents``.
    """
    if span is None:
        return None
    get_ctx = getattr(span, "get_span_context", None)
    if not callable(get_ctx):
        return span
    try:
        span_ctx = get_ctx()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return span
    if span_ctx is None:
        return span
    otel_trace = sys.modules.get("opentelemetry.trace")
    if otel_trace is None:
        try:
            from opentelemetry import trace as otel_trace
        except ImportError:
            return span
    non_recording_cls = getattr(otel_trace, "NonRecordingSpan", None)
    if not callable(non_recording_cls):
        return span
    if isinstance(non_recording_cls, type) and isinstance(span, non_recording_cls):
        return span
    try:
        return non_recording_cls(span_ctx)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return span


def build_litellm_parent_metadata(
    metadata: Mapping[str, object] | None = None,
    *,
    parent_span=None,
) -> dict[str, object] | None:
    """Build a ``litellm_metadata`` dict pinning ``litellm_parent_otel_span`` to the active span.

    LiteLLM's ``OpenTelemetry._get_span_context`` checks ``litellm_params["litellm_metadata"]``
    (Priority 1) before falling back to ambient ``trace.get_current_span()``, keeping LLM spans
    under the active ``trace_agent`` trace even when callbacks run on background threads or
    executors that do not inherit ``contextvars``. Storing a ``NonRecordingSpan`` (rather than
    the live recording span, which holds a ``threading.Lock``) keeps ``ModelSettings.extra_args``
    safe for ``dataclasses.asdict`` / ``copy.deepcopy`` while keeping ``metadata``
    JSON-serializable for providers such as OpenAI Responses.
    """
    incoming = metadata.get("litellm_parent_otel_span") if isinstance(metadata, Mapping) else None
    has_incoming = _is_valid_otel_span(incoming)
    span = (
        parent_span
        if _is_valid_otel_span(parent_span)
        else (current_otel_span() or (incoming if has_incoming else None))
    )
    if span is None:
        return None
    _ensure_session_span_processor()
    sid = current_session_id()
    if not sid and isinstance(metadata, Mapping):
        raw_sid = metadata.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            sid = raw_sid.strip()
    if not sid:
        sid = _span_session_id(span) or (_span_session_id(incoming) if has_incoming else "")
    if sid:
        _register_trace_session(span, sid)
        if has_incoming and incoming is not span:
            _register_trace_session(incoming, sid)
    merged: dict[str, object] = dict(metadata) if isinstance(metadata, Mapping) else {}
    target_span = incoming if has_incoming else span
    merged["litellm_parent_otel_span"] = _to_non_recording_span(target_span)
    return merged


def attach_litellm_parent_span(
    kwargs: dict[str, object],
    *,
    metadata: Mapping[str, object] | None = None,
    parent_span=None,
) -> dict[str, object]:
    """Attach ``litellm_metadata`` carrying ``litellm_parent_otel_span`` onto LiteLLM call kwargs."""
    existing = kwargs.get("litellm_metadata")
    base: dict[str, object] = {}
    raw_meta = metadata if isinstance(metadata, Mapping) else kwargs.get("metadata")
    if isinstance(raw_meta, Mapping):
        base.update(raw_meta)
    if isinstance(existing, Mapping):
        base.update(existing)
    parent_meta = build_litellm_parent_metadata(base, parent_span=parent_span)
    if parent_meta is not None:
        kwargs["litellm_metadata"] = parent_meta
    return kwargs
