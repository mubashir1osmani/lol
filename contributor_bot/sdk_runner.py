"""Shared OpenAI Agents SDK + LitellmModel runner used by all three Aria agents.

Lazy-imports ``openai-agents`` (``agents``) at call time so offline tests and
non-LLM bot commands run with zero third-party packages installed.
"""

import asyncio
import concurrent.futures
import contextvars
import os
from types import SimpleNamespace


def load_sdk():
    """Import the OpenAI Agents SDK and LitellmModel lazily."""
    try:
        from agents import (
            Agent,
            MaxTurnsExceeded,
            ModelSettings,
            RunContextWrapper,
            RunHooks,
            Runner,
            function_tool,
            set_tracing_disabled,
        )
        from agents.extensions.models.litellm_model import LitellmModel
    except ImportError as error:
        raise RuntimeError("openai-agents is not installed") from error
    return SimpleNamespace(
        Agent=Agent,
        Runner=Runner,
        ModelSettings=ModelSettings,
        LitellmModel=LitellmModel,
        function_tool=function_tool,
        RunContextWrapper=RunContextWrapper,
        RunHooks=RunHooks,
        MaxTurnsExceeded=MaxTurnsExceeded,
        set_tracing_disabled=set_tracing_disabled,
    )


def configure_sdk_tracing(sdk, config=None) -> None:
    """Keep OpenAI platform tracing off unless explicitly enabled or keyed."""
    flag = getattr(config, "review_agent_tracing", None) if config is not None else None
    if flag is True:
        sdk.set_tracing_disabled(False)
        return
    if flag is False or not os.environ.get("OPENAI_API_KEY", "").strip():
        sdk.set_tracing_disabled(True)


def bind_tool(sdk, name: str, description: str, fn, *, param_types: dict | None = None):
    """Bind a function_tool with real type objects so the SDK omits ``ctx`` from the schema."""
    fn.__annotations__["ctx"] = sdk.RunContextWrapper
    if param_types:
        for param_name, param_type in param_types.items():
            fn.__annotations__[param_name] = param_type
    fn.__annotations__["return"] = str
    return sdk.function_tool(
        name_override=name,
        description_override=description,
        strict_mode=False,
        use_docstring_info=False,
    )(fn)


def build_agent(
    sdk,
    *,
    name: str,
    instructions: str,
    model: str,
    tools=(),
    temperature: float = 0.2,
    max_tokens: int | None = None,
    metadata: dict | None = None,
):
    """Construct an OpenAI Agents SDK ``Agent`` backed by ``LitellmModel``."""
    settings_kwargs: dict = {"temperature": temperature}
    if max_tokens is not None:
        settings_kwargs["max_tokens"] = max_tokens
    if metadata:
        settings_kwargs["metadata"] = metadata
    return sdk.Agent(
        name=name,
        instructions=instructions,
        tools=list(tools),
        model=sdk.LitellmModel(model=model),
        model_settings=sdk.ModelSettings(**settings_kwargs),
    )


def extract_final_output(result) -> str:
    text = getattr(result, "final_output", None)
    if text is None:
        return ""
    return text if isinstance(text, str) else str(text)


def _has_running_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def run_agent_sync(
    agent,
    prompt: str,
    *,
    sdk,
    context=None,
    max_turns: int = 4,
    timeout: float | None = None,
    hooks=None,
):
    """Execute ``sdk.Runner.run`` synchronously while preserving OTel contextvars."""

    async def _invoke():
        kwargs: dict = {"max_turns": max_turns}
        if context is not None:
            kwargs["context"] = context
        if hooks is not None:
            kwargs["hooks"] = hooks
        run = sdk.Runner.run(agent, prompt, **kwargs)
        if timeout and timeout > 0:
            return await asyncio.wait_for(run, timeout)
        return await run

    if not _has_running_loop():
        return asyncio.run(_invoke())

    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, _invoke()).result()


def run_text_agent(
    *,
    name: str,
    instructions: str,
    prompt: str,
    model: str,
    config=None,
    agent_name: str | None = None,
    session_id: str | None = None,
    extra_metadata: dict | None = None,
    tools=(),
    context=None,
    max_turns: int = 4,
    temperature: float = 0.2,
    max_tokens: int | None = 700,
    timeout: float | None = None,
    hooks=None,
    sdk=None,
) -> str:
    """Build and run an OpenAI Agents SDK ``Agent`` via ``Runner.run`` and return its text."""
    from .tracing import build_sdk_trace_metadata, configure_litellm_tracing, current_agent_name

    configure_litellm_tracing()
    active_sdk = sdk if sdk is not None else load_sdk()
    configure_sdk_tracing(active_sdk, config)
    feature = agent_name or current_agent_name() or name
    metadata = build_sdk_trace_metadata(
        feature,
        session_id=session_id,
        extra=extra_metadata,
    )
    agent = build_agent(
        active_sdk,
        name=name,
        instructions=instructions,
        model=model,
        tools=tools,
        temperature=temperature,
        max_tokens=max_tokens,
        metadata=metadata,
    )
    result = run_agent_sync(
        agent,
        prompt,
        sdk=active_sdk,
        context=context,
        max_turns=max_turns,
        timeout=timeout,
        hooks=hooks,
    )
    return extract_final_output(result)
