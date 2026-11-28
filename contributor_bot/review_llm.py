"""LiteLLM written review. Imported only when a review actually runs.

The SDK is imported inside the call so the Friday roundup and contributor
roles keep working when the package is not installed.
"""

import json
import re
import time
from dataclasses import dataclass

from .reviews import (
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    format_finding_bullet,
    load_review_standards,
    normalize_verdict,
)
from .tracing import (
    AGENT_PR_REVIEW,
    build_trace_metadata,
    configure_litellm_tracing,
    current_agent_name,
    emit_llm_span,
    ensure_litellm_instrumented,
    is_litellm_completion_instrumented,
    is_litellm_responses_instrumented,
    is_tracing_enabled,
    llm_span_count,
    tool_span,
)

DIFF_CHUNK_CHARS = 20_000
DIFF_MAX_CHUNKS = 3

_SYSTEM_BASE = (
    "You review pull requests for BerriAI/litellm. "
    "Your notes are posted in Discord only. Do not approve, request changes, or sound like a GitHub review. "
    "Write like a busy senior maintainer on Discord: plain, direct, constructive, lowercase is fine. "
    "No praise padding, no 'Great PR!', no headings, no emojis, no em-dashes, no hedging, and no summary of what the PR does. "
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
) -> str:
    """One ``litellm.completion`` call. Provider keys come from the process environment."""
    try:
        import litellm
    except ImportError as error:
        raise RuntimeError("litellm is not installed") from error
    configure_litellm_tracing()
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 700,
        "timeout": timeout,
    }
    if metadata:
        kwargs["metadata"] = metadata
    if is_tracing_enabled() and not is_litellm_completion_instrumented():
        ensure_litellm_instrumented()
    need_fallback_span = is_tracing_enabled() and not is_litellm_completion_instrumented()
    if need_fallback_span:
        start_ns = time.time_ns()
        before_count = llm_span_count()
        try:
            response = litellm.completion(**kwargs)
            content = _extract_completion_content(response)
        except BaseException as exc:
            if llm_span_count() == before_count:
                emit_llm_span(
                    "litellm.completion",
                    model=model,
                    input_messages=messages,
                    input_value=messages,
                    error=exc,
                    start_time_ns=start_ns,
                    end_time_ns=time.time_ns(),
                )
            raise
        if llm_span_count() == before_count:
            emit_llm_span(
                "litellm.completion",
                model=model,
                input_messages=messages,
                input_value=messages,
                response=response,
                output_text=content,
                start_time_ns=start_ns,
                end_time_ns=time.time_ns(),
            )
        return content
    response = litellm.completion(**kwargs)
    return _extract_completion_content(response)


def _extract_completion_content(response: object) -> str:
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        raise RuntimeError("litellm returned an empty review")
    message = getattr(choices[0], "message", None)
    if message is None and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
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
    return ResponsesResult(
        id=resp_id,
        text=combined_text,
        tool_calls=tuple(tool_calls),
        raw=response,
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
    kwargs: dict = {
        "model": model,
        "input": input_data,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "timeout": timeout,
    }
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
    if is_tracing_enabled() and not is_litellm_responses_instrumented():
        ensure_litellm_instrumented()
    need_fallback_span = is_tracing_enabled() and not is_litellm_responses_instrumented()
    if need_fallback_span:
        input_messages: list[dict[str, object]] = []
        if instructions:
            input_messages.append({"role": "system", "content": instructions})
        if isinstance(input_data, str):
            input_messages.append({"role": "user", "content": input_data})
        elif isinstance(input_data, list):
            for item in input_data:
                if isinstance(item, dict) and item.get("role"):
                    input_messages.append({"role": item["role"], "content": item.get("content", "")})
        start_ns = time.time_ns()
        before_count = llm_span_count()
        try:
            response = litellm.responses(**kwargs)
            parsed = parse_responses_output(response)
        except BaseException as exc:
            if llm_span_count() == before_count:
                emit_llm_span(
                    "litellm.responses",
                    model=model,
                    input_messages=input_messages or None,
                    input_value=input_data,
                    error=exc,
                    start_time_ns=start_ns,
                    end_time_ns=time.time_ns(),
                )
            raise
        if llm_span_count() == before_count:
            out_text = parsed.text or (
                json.dumps([{"name": tc.name, "arguments": tc.arguments} for tc in parsed.tool_calls])
                if parsed.tool_calls
                else ""
            )
            emit_llm_span(
                "litellm.responses",
                model=model,
                input_messages=input_messages or None,
                input_value=input_data,
                response=response,
                output_text=out_text,
                start_time_ns=start_ns,
                end_time_ns=time.time_ns(),
            )
        return parsed
    response = litellm.responses(**kwargs)
    return parse_responses_output(response)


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
    caller = responses_fn or responses_litellm
    handlers = lookup_handlers or {}
    initial_tool_choice: str | dict = (
        "required" if handlers else {"type": "function", "name": decision_tool_name}
    )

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
        except Exception as error:
            if not _is_previous_response_id_error(error):
                raise
            result = caller(
                model,
                user_input,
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
            user_input,
            instructions=instructions,
            tools=tools,
            tool_choice=initial_tool_choice,
            previous_response_id=None,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            metadata=metadata,
        )

    stateless_history: list[dict] = [{"role": "user", "content": user_input}]
    rounds = 0
    while True:
        for tc in result.tool_calls:
            if tc.name == decision_tool_name:
                return tc.parsed_arguments, tc.arguments, result.id, tc.call_id

        requested_lookups = [tc for tc in result.tool_calls if tc.name in handlers]
        if not requested_lookups or rounds >= max(0, int(max_lookup_rounds)):
            return _extract_json_dict(result.text), result.text, result.id, None

        rounds += 1
        call_outputs: list[dict] = []
        for tc in requested_lookups:
            stateless_history.append({
                "type": "function_call",
                "call_id": tc.call_id,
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
            output_item = {
                "type": "function_call_output",
                "call_id": tc.call_id,
                "output": out_str,
            }
            call_outputs.append(output_item)
            stateless_history.append(output_item)

        next_choice: str | dict = (
            {"type": "function", "name": decision_tool_name}
            if rounds >= max_lookup_rounds
            else "required"
        )
        if result.id:
            try:
                result = caller(
                    model,
                    call_outputs,
                    instructions=instructions,
                    tools=tools,
                    tool_choice=next_choice,
                    previous_response_id=result.id,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    timeout=timeout,
                    metadata=metadata,
                )
                continue
            except Exception as error:
                if not _is_previous_response_id_error(error):
                    raise
        result = caller(
            model,
            list(stateless_history),
            instructions=instructions,
            tools=tools,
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
