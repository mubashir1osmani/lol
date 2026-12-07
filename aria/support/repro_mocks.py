"""Composable local HTTP mock provider server for isolated support repros.

Runs purely on Python's stdlib (``http.server.ThreadingHTTPServer``) so it works
identically inside offline unit tests, locked-down subprocess sandboxes, and
Render Sandboxes with zero third-party dependencies and zero real provider keys.

Supports common provider failure modes:
- Arbitrary HTTP status codes (400, 401, 429, 500, 502, 503, ...) with realistic
  OpenAI, Gemini, or Anthropic error JSON envelopes
- Per-endpoint response sequences (e.g. turn 1 returns a Gemini tool call with a
  259-char packed thought_signature ``call_id``, turn 2 returns 503 UNAVAILABLE)
- Request validation rules:
  - ``max_call_id_len`` (e.g. OpenAI's 64-char ``call_id`` limit with exact
    ``Invalid 'input[N].call_id': string too long...`` error shape)
  - ``require_call_id_match`` (rejects mismatched tool_call_id / call_id pairs)
  - ``required_params`` and ``forbidden_params``
- Composable tool-call ID formats (``call_id_prefix``, ``call_id_length``,
  explicit ``tool_calls``)
- Health check (``GET /health``), request inspection (``GET /mock/requests``),
  and state reset (``POST /mock/reset``) for running repro + candidate fix in
  the same sandbox.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any
from urllib.parse import urlsplit

_DEFAULT_PORT = 4019
_MAX_ROUTES = 20
_MAX_SEQUENCE = 10
_MAX_RECORDED_REQUESTS = 100


def _clip(text: object, limit: int = 300) -> str:
    return " ".join(str(text or "").split())[:limit]


def _normalize_validate(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    max_len = raw.get("max_call_id_len")
    if isinstance(max_len, int) and not isinstance(max_len, bool) and 1 <= max_len <= 1024:
        out["max_call_id_len"] = max_len
    if "require_call_id_match" in raw:
        out["require_call_id_match"] = bool(raw.get("require_call_id_match"))
    if isinstance(raw.get("required_params"), list):
        out["required_params"] = [
            str(p).strip() for p in raw["required_params"] if isinstance(p, str) and p.strip()
        ][:20]
    if isinstance(raw.get("forbidden_params"), list):
        out["forbidden_params"] = [
            str(p).strip() for p in raw["forbidden_params"] if isinstance(p, str) and p.strip()
        ][:20]
    field_style = str(raw.get("call_id_error_field") or "").strip().lower()
    if field_style in {"input", "messages", "auto"}:
        out["call_id_error_field"] = field_style
    return out


def _normalize_step(raw: object, *, default_provider: str = "openai") -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"status_code": 200, "provider": default_provider}
    provider = str(raw.get("provider") or default_provider).strip().lower()
    if provider not in {"openai", "gemini", "anthropic", "custom"}:
        provider = default_provider
    raw_status = raw.get("status_code", 200)
    try:
        status_code = int(raw_status)
    except (TypeError, ValueError):
        status_code = 200
    status_code = max(100, min(599, status_code))

    step: dict[str, Any] = {
        "provider": provider,
        "status_code": status_code,
    }
    for key in (
        "response_text",
        "error_message",
        "error_type",
        "error_code",
        "error_param",
        "error_status",
        "call_id_prefix",
    ):
        val = raw.get(key)
        if isinstance(val, str) and val:
            step[key] = val[:500]
    raw_cid_len = raw.get("call_id_length")
    if isinstance(raw_cid_len, int) and not isinstance(raw_cid_len, bool) and 1 <= raw_cid_len <= 1024:
        step["call_id_length"] = raw_cid_len
    if isinstance(raw.get("tool_calls"), list):
        step["tool_calls"] = [tc for tc in raw["tool_calls"][:10] if isinstance(tc, dict)]
    if isinstance(raw.get("response_body"), dict):
        step["response_body"] = raw["response_body"]
    if isinstance(raw.get("error_body"), dict):
        step["error_body"] = raw["error_body"]
    if isinstance(raw.get("headers"), dict):
        step["headers"] = {
            str(k)[:80]: str(v)[:200]
            for k, v in list(raw["headers"].items())[:10]
            if isinstance(k, str)
        }
    validate = _normalize_validate(raw.get("validate"))
    if validate:
        step["validate"] = validate
    return step


def default_mock_routes() -> list[dict[str, Any]]:
    """Default composable mock provider routes when none are specified."""
    return [
        {
            "path_prefix": "/openai",
            "provider": "openai",
            "status_code": 200,
            "response_text": "Mock OpenAI response",
            "validate": {
                "max_call_id_len": 64,
                "require_call_id_match": True,
            },
        },
        {
            "path_prefix": "/gemini",
            "provider": "gemini",
            "status_code": 200,
            "response_text": "Mock Gemini response",
        },
        {
            "path_prefix": "/anthropic",
            "provider": "anthropic",
            "status_code": 200,
            "response_text": "Mock Anthropic response",
        },
    ]


def validate_mock_config(raw: object) -> dict[str, Any]:
    """Normalize and validate an untrusted mock provider config dict."""
    if not isinstance(raw, dict):
        return {"routes": default_mock_routes()}
    raw_routes = raw.get("routes")
    if not isinstance(raw_routes, list) or not raw_routes:
        return {"routes": default_mock_routes()}

    routes: list[dict[str, Any]] = []
    for item in raw_routes[:_MAX_ROUTES]:
        if not isinstance(item, dict):
            continue
        prefix = str(item.get("path_prefix") or "/").strip()
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        provider = str(item.get("provider") or "").strip().lower()
        if not provider:
            if prefix.startswith("/gemini"):
                provider = "gemini"
            elif prefix.startswith("/anthropic"):
                provider = "anthropic"
            else:
                provider = "openai"
        if provider not in {"openai", "gemini", "anthropic", "custom"}:
            provider = "openai"

        route = _normalize_step(item, default_provider=provider)
        route["path_prefix"] = prefix[:200]
        method = str(item.get("method") or "POST").strip().upper()
        route["method"] = method if method in {"GET", "POST", "PUT", "DELETE", "ANY"} else "POST"
        if isinstance(item.get("sequence"), list) and item["sequence"]:
            route["sequence"] = [
                _normalize_step(s, default_provider=provider)
                for s in item["sequence"][:_MAX_SEQUENCE]
                if isinstance(s, dict)
            ]
        routes.append(route)

    if not routes:
        routes = default_mock_routes()
    return {"routes": routes}


def _make_call_id(prefix: str, length: int, index: int) -> str:
    base = prefix or "call_"
    if length <= len(base):
        return base[:length]
    suffix = f"_{index}_"
    pad_len = max(0, length - len(base) - len(suffix))
    # Deterministic printable filler mimicking Gemini 3 base64-encoded thought_signature tokens.
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    filler = "".join(alphabet[(i * 7 + index * 13) % len(alphabet)] for i in range(pad_len))
    return f"{base}{suffix}{filler}"[:length]


def _extract_call_ids_from_request(body: dict[str, Any]) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Return ``(all_call_ids, tool_result_pairs)`` from OpenAI Chat or Responses payloads.

    Each entry in ``all_call_ids`` is ``(field_path, call_id, role_kind)`` where
    ``role_kind`` is ``"call"`` (assistant/model invocation) or ``"output"``
    (tool/function_call_output response).
    """
    found: list[tuple[str, str, str]] = []
    declared_calls: list[tuple[str, str]] = []
    outputs: list[tuple[str, str]] = []

    raw_input = body.get("input")
    if isinstance(raw_input, list):
        for idx, item in enumerate(raw_input):
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").strip().lower()
            cid = item.get("call_id")
            if isinstance(cid, str) and cid:
                path = f"input[{idx}].call_id"
                if item_type == "function_call":
                    found.append((path, cid, "call"))
                    declared_calls.append((path, cid))
                elif item_type == "function_call_output":
                    found.append((path, cid, "output"))
                    outputs.append((path, cid))
                else:
                    found.append((path, cid, "call"))
                    declared_calls.append((path, cid))
            tool_calls = item.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc_idx, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id:
                        path = f"input[{idx}].call_id"
                        found.append((path, tc_id, "call"))
                        declared_calls.append((path, tc_id))
            tc_resp_id = item.get("tool_call_id")
            if isinstance(tc_resp_id, str) and tc_resp_id:
                path = f"input[{idx}].call_id"
                found.append((path, tc_resp_id, "output"))
                outputs.append((path, tc_resp_id))

    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        for idx, msg in enumerate(raw_messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc_idx, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id:
                        path = f"messages[{idx}].tool_calls[{tc_idx}].id"
                        found.append((path, tc_id, "call"))
                        declared_calls.append((path, tc_id))
            tc_resp_id = msg.get("tool_call_id")
            if isinstance(tc_resp_id, str) and tc_resp_id:
                path = f"messages[{idx}].tool_call_id"
                found.append((path, tc_resp_id, "output"))
                outputs.append((path, tc_resp_id))
            elif role == "tool" and isinstance(msg.get("call_id"), str) and msg["call_id"]:
                path = f"messages[{idx}].call_id"
                found.append((path, msg["call_id"], "output"))
                outputs.append((path, msg["call_id"]))

    declared_set = {cid for _, cid in declared_calls}
    unmatched = [(path, cid) for path, cid in outputs if cid not in declared_set]
    return found, unmatched


def _validate_request_payload(
    body: dict[str, Any],
    validate: dict[str, Any],
    provider: str,
) -> tuple[int, dict[str, Any]] | None:
    if not validate:
        return None

    for param in validate.get("required_params") or ():
        if param not in body or body.get(param) is None:
            return 400, _build_error_payload(
                provider,
                400,
                message=f"Missing required parameter: '{param}'.",
                error_type="invalid_request_error",
                error_param=param,
                error_code="missing_required_parameter",
            )

    for param in validate.get("forbidden_params") or ():
        if param in body and body.get(param) is not None:
            return 400, _build_error_payload(
                provider,
                400,
                message=f"Unsupported parameter: '{param}' is not supported with this model.",
                error_type="invalid_request_error",
                error_param=param,
                error_code="unsupported_parameter",
            )

    all_ids, unmatched_outputs = _extract_call_ids_from_request(body)
    max_len = validate.get("max_call_id_len")
    field_style = str(validate.get("call_id_error_field") or "auto")
    if isinstance(max_len, int):
        for idx_pos, (field_path, cid, _kind) in enumerate(all_ids):
            if len(cid) > max_len:
                reported_path = field_path
                if field_style == "input" and not field_path.startswith("input["):
                    reported_path = f"input[{idx_pos}].call_id"
                msg = (
                    f"Invalid '{reported_path}': string too long. "
                    f"Expected a string with maximum length {max_len}, "
                    f"but got a string with length {len(cid)}."
                )
                return 400, _build_error_payload(
                    provider,
                    400,
                    message=msg,
                    error_type="invalid_request_error",
                    error_param=reported_path,
                    error_code="string_above_max_length",
                )

    if validate.get("require_call_id_match") and unmatched_outputs:
        path, cid = unmatched_outputs[0]
        return 400, _build_error_payload(
            provider,
            400,
            message=f"Invalid '{path}': no tool call found for call_id '{cid[:80]}'.",
            error_type="invalid_request_error",
            error_param=path,
            error_code="invalid_call_id",
        )

    return None


def _build_error_payload(
    provider: str,
    status_code: int,
    *,
    message: str = "",
    error_type: str = "",
    error_param: str = "",
    error_code: str = "",
    error_status: str = "",
) -> dict[str, Any]:
    if provider == "gemini":
        default_status = {
            400: "INVALID_ARGUMENT",
            401: "UNAUTHENTICATED",
            403: "PERMISSION_DENIED",
            404: "NOT_FOUND",
            429: "RESOURCE_EXHAUSTED",
            500: "INTERNAL",
            503: "UNAVAILABLE",
        }.get(status_code, "UNKNOWN")
        default_msg = (
            "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."
            if status_code == 503
            else f"Mock Gemini error (HTTP {status_code})"
        )
        return {
            "error": {
                "code": status_code,
                "message": message or default_msg,
                "status": error_status or default_status,
            }
        }
    if provider == "anthropic":
        return {
            "type": "error",
            "error": {
                "type": error_type or ("overloaded_error" if status_code == 529 else "api_error"),
                "message": message or f"Mock Anthropic error (HTTP {status_code})",
            },
        }
    return {
        "error": {
            "message": message or f"Mock OpenAI error (HTTP {status_code})",
            "type": error_type or ("invalid_request_error" if status_code == 400 else "server_error"),
            "param": error_param or None,
            "code": error_code or None,
        }
    }


def _build_tool_calls_from_step(step: dict[str, Any]) -> list[dict[str, Any]]:
    raw_tcs = step.get("tool_calls")
    cid_prefix = str(step.get("call_id_prefix") or "call_")
    cid_len = step.get("call_id_length")
    if isinstance(raw_tcs, list) and raw_tcs:
        built: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tcs):
            raw_id = str(tc.get("id") or "")
            if not raw_id and isinstance(cid_len, int):
                raw_id = _make_call_id(cid_prefix, cid_len, idx)
            elif not raw_id:
                raw_id = f"{cid_prefix}{idx + 1}"
            name = str(tc.get("name") or "lookup_tool")
            args = tc.get("arguments")
            if isinstance(args, dict):
                args_str = json.dumps(args)
            elif isinstance(args, str):
                args_str = args
            else:
                args_str = "{}"
            built.append({"id": raw_id, "name": name, "arguments": args_str})
        return built
    if isinstance(cid_len, int):
        return [
            {
                "id": _make_call_id(cid_prefix, cid_len, 0),
                "name": "lookup_tool",
                "arguments": "{}",
            }
        ]
    return []


def _build_success_payload(path: str, body: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    if isinstance(step.get("response_body"), dict):
        return step["response_body"]

    provider = str(step.get("provider") or "openai")
    model = str(body.get("model") or f"mock-{provider}")
    text = str(step.get("response_text") or f"Hello from mock {provider}")
    tool_calls = _build_tool_calls_from_step(step)
    now = int(time.time())

    if provider == "gemini" and ":generateContent" in path:
        parts: list[dict[str, Any]] = []
        if tool_calls:
            for tc in tool_calls:
                try:
                    parsed_args = json.loads(tc["arguments"])
                except ValueError:
                    parsed_args = {}
                parts.append(
                    {
                        "functionCall": {
                            "id": tc["id"],
                            "name": tc["name"],
                            "args": parsed_args if isinstance(parsed_args, dict) else {},
                        }
                    }
                )
        else:
            parts.append({"text": text})
        return {
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 8,
                "totalTokenCount": 18,
            },
        }

    if provider == "anthropic" or path.rstrip("/").endswith("/messages"):
        content_blocks: list[dict[str, Any]] = []
        if tool_calls:
            for tc in tool_calls:
                try:
                    parsed_args = json.loads(tc["arguments"])
                except ValueError:
                    parsed_args = {}
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": parsed_args if isinstance(parsed_args, dict) else {},
                    }
                )
            stop_reason = "tool_use"
        else:
            content_blocks.append({"type": "text", "text": text})
            stop_reason = "end_turn"
        return {
            "id": "msg_mock_1",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 10, "output_tokens": 8},
        }

    if "/responses" in path:
        output_items: list[dict[str, Any]] = []
        if tool_calls:
            for tc in tool_calls:
                output_items.append(
                    {
                        "type": "function_call",
                        "id": f"fc_{tc['id'][:20]}",
                        "call_id": tc["id"],
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    }
                )
        else:
            output_items.append(
                {
                    "id": "msg_mock_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
            )
        return {
            "id": "resp_mock_1",
            "object": "response",
            "created_at": now,
            "status": "completed",
            "model": model,
            "output": output_items,
            "usage": {"input_tokens": 10, "output_tokens": 8, "total_tokens": 18},
        }

    # OpenAI-compatible Chat Completions (default)
    if tool_calls:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in tool_calls
            ],
        }
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": text}
        finish_reason = "stop"
    return {
        "id": "chatcmpl-mock-1",
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


class MockServerState:
    """Thread-safe mutable state for one mock server instance."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = validate_mock_config(config)
        self.routes: list[dict[str, Any]] = list(self.config["routes"])
        # Sort longest prefix first so specific paths override broad prefixes.
        self.routes.sort(key=lambda r: len(str(r.get("path_prefix") or "")), reverse=True)
        self._lock = threading.Lock()
        self._route_hits: dict[int, int] = {}
        self._requests: list[dict[str, Any]] = []

    def reset(self) -> None:
        with self._lock:
            self._route_hits.clear()
            self._requests.clear()

    def recorded_requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)

    def handle_request(self, method: str, raw_path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        path = urlsplit(raw_path).path or "/"
        matched_idx: int | None = None
        matched_route: dict[str, Any] | None = None
        for idx, route in enumerate(self.routes):
            prefix = str(route.get("path_prefix") or "/")
            route_method = str(route.get("method") or "POST").upper()
            if route_method != "ANY" and route_method != method.upper():
                continue
            if path.startswith(prefix):
                matched_idx = idx
                matched_route = route
                break

        if matched_route is None or matched_idx is None:
            status = 404
            payload = {"error": {"message": f"No mock route matched {method} {path}"}}
            self._record(method, path, status, body, error=payload["error"]["message"])
            return status, payload, {}

        with self._lock:
            hit_num = self._route_hits.get(matched_idx, 0)
            self._route_hits[matched_idx] = hit_num + 1

        seq = matched_route.get("sequence")
        if isinstance(seq, list) and seq:
            step = dict(seq[min(hit_num, len(seq) - 1)])
            # Inherit route-level validate rules if step doesn't override them.
            if "validate" not in step and "validate" in matched_route:
                step["validate"] = matched_route["validate"]
        else:
            step = matched_route

        provider = str(step.get("provider") or "openai")
        headers = dict(step.get("headers") or {})

        # Step status >= 400 takes precedence (e.g. Gemini 503 high demand).
        status_code = int(step.get("status_code") or 200)
        if status_code >= 400:
            if isinstance(step.get("error_body"), dict):
                payload = step["error_body"]
            else:
                payload = _build_error_payload(
                    provider,
                    status_code,
                    message=str(step.get("error_message") or ""),
                    error_type=str(step.get("error_type") or ""),
                    error_param=str(step.get("error_param") or ""),
                    error_code=str(step.get("error_code") or ""),
                    error_status=str(step.get("error_status") or ""),
                )
            err_msg = _clip((payload.get("error") or {}).get("message") if isinstance(payload.get("error"), dict) else payload)
            self._record(method, path, status_code, body, error=err_msg)
            return status_code, payload, headers

        validation_err = _validate_request_payload(body, step.get("validate") or {}, provider)
        if validation_err is not None:
            v_status, v_payload = validation_err
            err_msg = _clip((v_payload.get("error") or {}).get("message") if isinstance(v_payload.get("error"), dict) else v_payload)
            self._record(method, path, v_status, body, error=err_msg)
            return v_status, v_payload, headers

        payload = _build_success_payload(path, body, step)
        self._record(method, path, status_code, body, error="")
        return status_code, payload, headers

    def _record(
        self,
        method: str,
        path: str,
        status_code: int,
        body: dict[str, Any],
        *,
        error: str,
    ) -> None:
        all_ids, _ = _extract_call_ids_from_request(body)
        entry: dict[str, Any] = {
            "method": method.upper(),
            "path": path[:160],
            "model": str(body.get("model") or "")[:80],
            "status_code": int(status_code),
            "call_id_lengths": [len(cid) for _, cid, _ in all_ids[:10]],
        }
        if error:
            entry["error"] = _clip(error, 200)
        with self._lock:
            if len(self._requests) < _MAX_RECORDED_REQUESTS:
                self._requests.append(entry)


def _make_handler_class(state: MockServerState) -> type[BaseHTTPRequestHandler]:
    class _SupportMockHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra_headers or {}).items():
                if "\r" not in k and "\n" not in k and "\r" not in v and "\n" not in v:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = 0
            if length <= 0 or length > 2_000_000:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8", errors="replace"))
                return parsed if isinstance(parsed, dict) else {}
            except ValueError:
                return {}

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if path == "/mock/requests":
                self._send_json(200, {"requests": state.recorded_requests()})
                return
            if path.endswith("/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "mock-model", "object": "model", "owned_by": "aria-mock"}],
                    },
                )
                return
            status, payload, headers = state.handle_request("GET", self.path, {})
            self._send_json(status, payload, headers)

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if path == "/mock/reset":
                state.reset()
                self._send_json(200, {"reset": True})
                return
            body = self._read_json()
            status, payload, headers = state.handle_request("POST", self.path, body)
            self._send_json(status, payload, headers)

    return _SupportMockHandler


class SupportMockServer:
    """In-process local loopback HTTP mock server (``127.0.0.1`` only)."""

    def __init__(self, mock_config: dict[str, Any] | None = None, *, port: int = 0) -> None:
        self.state = MockServerState(mock_config or {})
        self._httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), _make_handler_class(self.state))
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> SupportMockServer:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                name="aria-support-mock-server",
                daemon=True,
            )
            self._thread.start()
        return self

    def reset(self) -> None:
        self.state.reset()

    def recorded_requests(self) -> list[dict[str, Any]]:
        return self.state.recorded_requests()

    def stop(self) -> None:
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> SupportMockServer:
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()


def gemini_openai_call_id_mock_config(
    *,
    max_call_id_len: int = 64,
    gemini_call_id_len: int = 259,
    gemini_first_call_returns_tool_call: bool = False,
) -> dict[str, Any]:
    """Preset mock config reproducing Gemini 503 -> OpenAI 64-char call_id rejection."""
    gemini_route: dict[str, Any]
    if gemini_first_call_returns_tool_call:
        gemini_route = {
            "path_prefix": "/gemini",
            "provider": "gemini",
            "sequence": [
                {
                    "status_code": 200,
                    "provider": "gemini",
                    "call_id_prefix": "call_gemini3_thought_sig",
                    "call_id_length": gemini_call_id_len,
                    "tool_calls": [
                        {
                            "name": "get_weather",
                            "arguments": {"city": "San Francisco"},
                        }
                    ],
                },
                {
                    "status_code": 503,
                    "provider": "gemini",
                    "error_status": "UNAVAILABLE",
                    "error_message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",
                },
            ],
        }
    else:
        gemini_route = {
            "path_prefix": "/gemini",
            "provider": "gemini",
            "status_code": 503,
            "error_status": "UNAVAILABLE",
            "error_message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",
        }

    return {
        "routes": [
            gemini_route,
            {
                "path_prefix": "/openai",
                "provider": "openai",
                "status_code": 200,
                "response_text": "OpenAI fallback succeeded with valid short call_id",
                "validate": {
                    "max_call_id_len": max_call_id_len,
                    "require_call_id_match": True,
                },
            },
        ]
    }


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aria local mock provider server")
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT)
    parser.add_argument("--config", type=str, default="")
    args = parser.parse_args(argv)
    cfg: dict[str, Any] = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict):
                cfg = loaded
    state = MockServerState(cfg)
    httpd = ThreadingHTTPServer(("127.0.0.1", int(args.port)), _make_handler_class(state))
    httpd.serve_forever()


if __name__ == "__main__":
    _main()
