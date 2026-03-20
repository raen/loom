"""OpenAI-compatible provider adapter (Responses API)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import openai

from .protocol import (
    DoneEvent,
    ErrorEvent,
    FunctionCallDeltaEvent,
    FunctionCallDoneEvent,
    Provider,
    ProviderFunctionCallOutput,
    ProviderOutputItem,
    ProviderReasoningOutput,
    ProviderRequest,
    ProviderResponse,
    ProviderStreamEvent,
    ProviderTextOutput,
    ProviderUsage,
    ReasoningDeltaEvent,
    ReasoningDoneEvent,
    TextDeltaEvent,
    TextDoneEvent,
    check_cancelled,
)
from .protocol import ProviderInputItem


@dataclass
class OpenAIConfig:
    api_key: str
    name: str = "openai"
    base_url: str | None = None
    default_model: str | None = None
    default_headers: dict[str, str] | None = None


# ─── Input mapping ───────────────────────────────────────────────────────────


def _to_openai_input(items: list[ProviderInputItem]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in items:
        match item.type:
            case "message":
                if isinstance(item.content, str):
                    content: Any = item.content
                else:
                    parts = []
                    for part in item.content:
                        if part.type == "text":
                            parts.append({"type": "input_text", "text": part.text})
                        elif hasattr(part, "uri"):
                            parts.append({"type": "input_image", "image_url": part.uri, "detail": "auto"})
                        elif hasattr(part, "data"):
                            url = f"data:{part.mime_type};base64,{part.data}"
                            parts.append({"type": "input_image", "image_url": url, "detail": "auto"})
                    content = parts
                result.append({"role": item.role, "content": content})
            case "function_call":
                result.append({
                    "type": "function_call",
                    "call_id": item.call_id,
                    "name": item.name,
                    "arguments": json.dumps(item.arguments),
                })
            case "function_result":
                result.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": item.output,
                })
            case "reasoning":
                pass  # Skip reasoning — OpenAI doesn't accept them as input
    return result


def _to_openai_tools(tools: list[Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    mapped = []
    for t in tools:
        if isinstance(t, dict):
            tool_type = t.get("type")
        else:
            tool_type = getattr(t, "type", None)

        if tool_type == "web_search":
            mapped.append({"type": "web_search_preview"})
        elif tool_type == "function":
            if isinstance(t, dict):
                mapped.append({
                    "type": "function",
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {}),
                    "strict": False,
                })
            else:
                mapped.append({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": False,
                })
    return mapped if mapped else None


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _safe_parse_json(s: str) -> dict[str, Any]:
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return {}


# ─── Output mapping ─────────────────────────────────────────────────────────


def _from_openai_output(items: list[Any]) -> list[ProviderOutputItem]:
    result: list[ProviderOutputItem] = []
    for item in items:
        item_type = item.type if hasattr(item, "type") else item.get("type")

        if item_type == "message":
            content_parts = item.content if hasattr(item, "content") else item.get("content", [])
            text = "".join(
                c.text if hasattr(c, "text") else c.get("text", "")
                for c in content_parts
                if (c.type if hasattr(c, "type") else c.get("type")) == "output_text"
            )
            if text:
                result.append(ProviderTextOutput(text=text))

        elif item_type == "function_call":
            call_id = item.call_id if hasattr(item, "call_id") else item.get("call_id", "")
            name = item.name if hasattr(item, "name") else item.get("name", "")
            args_str = item.arguments if hasattr(item, "arguments") else item.get("arguments", "{}")
            result.append(ProviderFunctionCallOutput(
                call_id=call_id,
                name=name,
                arguments=_safe_parse_json(args_str),
            ))

        elif item_type == "reasoning":
            summary_parts = item.summary if hasattr(item, "summary") else item.get("summary", [])
            text = "".join(
                s.text if hasattr(s, "text") else s.get("text", "")
                for s in summary_parts
                if (s.type if hasattr(s, "type") else s.get("type")) == "summary_text"
            )
            if text:
                result.append(ProviderReasoningOutput(text=text, provider="openai"))

    return result


def _has_tool_calls(output: list[Any]) -> bool:
    return any(
        (o.type if hasattr(o, "type") else o.get("type")) == "function_call"
        for o in output
    )


# ─── Stream accumulator ─────────────────────────────────────────────────────


@dataclass
class _StreamState:
    output: dict[int, Any] = field(default_factory=dict)
    fn_call_meta: dict[int, tuple[str, str]] = field(default_factory=dict)  # index -> (callId, name)


# ─── Provider implementation ────────────────────────────────────────────────


class OpenAIProvider:
    def __init__(self, config: OpenAIConfig) -> None:
        self.name = config.name
        self._config = config
        self._client = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            default_headers=config.default_headers,
        )

    async def generate(
        self,
        request: ProviderRequest,
        cancel_event: asyncio.Event | None = None,
    ) -> ProviderResponse:
        check_cancelled(cancel_event)

        params: dict[str, Any] = {
            "model": request.model,
            "input": _to_openai_input(request.input),
        }
        if request.instructions:
            params["instructions"] = request.instructions
        tools = _to_openai_tools(request.tools)
        if tools:
            params["tools"] = tools
        if request.temperature is not None:
            params["temperature"] = request.temperature
        if request.max_tokens is not None:
            params["max_output_tokens"] = request.max_tokens

        response = await self._client.responses.create(**params)

        output = _from_openai_output(response.output)
        usage = None
        if response.usage:
            usage = ProviderUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.total_tokens,
                cached_tokens=getattr(
                    getattr(response.usage, "input_tokens_details", None),
                    "cached_tokens", 0,
                ) or 0,
            )

        return ProviderResponse(
            id=response.id,
            model=response.model,
            output=output,
            finish_reason="tool_calls" if _has_tool_calls(response.output) else "stop",
            usage=usage,
        )

    async def stream(
        self,
        request: ProviderRequest,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[ProviderStreamEvent]:
        check_cancelled(cancel_event)

        params: dict[str, Any] = {
            "model": request.model,
            "input": _to_openai_input(request.input),
            "stream": True,
        }
        if request.instructions:
            params["instructions"] = request.instructions
        tools = _to_openai_tools(request.tools)
        if tools:
            params["tools"] = tools
        if request.temperature is not None:
            params["temperature"] = request.temperature
        if request.max_tokens is not None:
            params["max_output_tokens"] = request.max_tokens

        raw_stream = await self._client.responses.create(**params)
        state = _StreamState()

        async for event in raw_stream:
            event_type = event.type

            # Track output items for fn call metadata
            if event_type == "response.output_item.added":
                state.output[event.output_index] = event.item
                if hasattr(event.item, "type") and event.item.type == "function_call":
                    state.fn_call_meta[event.output_index] = (
                        event.item.call_id,
                        event.item.name,
                    )

            elif event_type == "response.output_text.delta":
                yield TextDeltaEvent(delta=event.delta)

            elif event_type == "response.output_text.done":
                yield TextDoneEvent(text=event.text)

            elif event_type == "response.function_call_arguments.delta":
                meta = state.fn_call_meta.get(event.output_index)
                if meta:
                    yield FunctionCallDeltaEvent(
                        call_id=meta[0], name=meta[1], arguments_delta=event.delta,
                    )

            elif event_type == "response.function_call_arguments.done":
                meta = state.fn_call_meta.get(event.output_index)
                if meta:
                    yield FunctionCallDoneEvent(
                        call_id=meta[0], name=meta[1], arguments=_safe_parse_json(event.arguments),
                    )

            elif event_type == "response.reasoning_summary_text.delta":
                yield ReasoningDeltaEvent(delta=event.delta)

            elif event_type == "response.reasoning_summary_text.done":
                yield ReasoningDoneEvent(text=event.text)

            elif event_type == "response.failed":
                error_msg = "Response failed"
                if hasattr(event.response, "error") and event.response.error:
                    error_msg = getattr(event.response.error, "message", error_msg)
                yield ErrorEvent(
                    error=error_msg,
                    code=getattr(getattr(event.response, "error", None), "code", None),
                )

            elif event_type == "response.completed":
                resp = event.response
                output = _from_openai_output(resp.output)
                usage = None
                if resp.usage:
                    usage = ProviderUsage(
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                        total_tokens=resp.usage.total_tokens,
                        cached_tokens=getattr(
                            getattr(resp.usage, "input_tokens_details", None),
                            "cached_tokens", 0,
                        ) or 0,
                    )
                yield DoneEvent(response=ProviderResponse(
                    id=resp.id,
                    model=resp.model,
                    output=output,
                    finish_reason="tool_calls" if _has_tool_calls(resp.output) else "stop",
                    usage=usage,
                ))


def create_openai_provider(config: OpenAIConfig) -> OpenAIProvider:
    return OpenAIProvider(config)
