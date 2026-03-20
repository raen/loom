"""Gemini provider adapter using google-genai SDK."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncIterator

from google import genai
from google.genai import types

from .protocol import (
    DoneEvent,
    ErrorEvent,
    FunctionCallDoneEvent,
    ProviderFunctionCallOutput,
    ProviderOutputItem,
    ProviderReasoningOutput,
    ProviderRequest,
    ProviderResponse,
    ProviderStreamEvent,
    ProviderTextOutput,
    ProviderUsage,
    TextDeltaEvent,
    TextDoneEvent,
    check_cancelled,
)


@dataclass
class GeminiConfig:
    api_key: str
    name: str = "gemini"


# ─── Input mapping ───────────────────────────────────────────────────────────


def _to_gemini_contents(
    items: list[Any],
) -> list[types.Content]:
    contents: list[types.Content] = []
    for item in items:
        if item.type == "message":
            role = "model" if item.role == "assistant" else "user"
            text = (
                item.content
                if isinstance(item.content, str)
                else "".join(p.text for p in item.content if p.type == "text")
            )
            if text:
                contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
        elif item.type == "function_call":
            contents.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name=item.name,
                                args=item.arguments,
                            )
                        )
                    ],
                )
            )
        elif item.type == "function_result":
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                name=item.name,
                                response={"result": item.output},
                            )
                        )
                    ],
                )
            )
    return contents


def _to_gemini_tools(tools: list[Any] | None) -> list[types.Tool] | None:
    if not tools:
        return None
    declarations = []
    for t in tools:
        if isinstance(t, dict):
            if t.get("type") != "function":
                continue
            declarations.append(
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t.get("description", ""),
                    parameters=t.get("parameters"),
                )
            )
        else:
            if getattr(t, "type", None) != "function":
                continue
            declarations.append(
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters=t.parameters,
                )
            )
    return [types.Tool(function_declarations=declarations)] if declarations else None


# ─── Output mapping ──────────────────────────────────────────────────────────


def _from_gemini_response(response: Any) -> list[ProviderOutputItem]:
    result: list[ProviderOutputItem] = []
    for candidate in response.candidates or []:
        if not candidate.content or not candidate.content.parts:
            continue
        for part in candidate.content.parts:
            if part.text:
                result.append(ProviderTextOutput(text=part.text))
            elif part.function_call:
                fc = part.function_call
                result.append(
                    ProviderFunctionCallOutput(
                        call_id=f"call_{fc.name}_{id(part)}",
                        name=fc.name,
                        arguments=dict(fc.args) if fc.args else {},
                    )
                )
    return result


def _has_function_calls(output: list[ProviderOutputItem]) -> bool:
    return any(o.type == "function_call" for o in output)


def _extract_usage(response: Any) -> ProviderUsage | None:
    um = getattr(response, "usage_metadata", None)
    if not um:
        return None
    input_tokens = getattr(um, "prompt_token_count", 0) or 0
    output_tokens = getattr(um, "candidates_token_count", 0) or 0
    cached = getattr(um, "cached_content_token_count", 0) or 0
    return ProviderUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        cached_tokens=cached,
    )


# ─── Provider implementation ────────────────────────────────────────────────


class GeminiProvider:
    def __init__(self, config: GeminiConfig) -> None:
        self.name = config.name
        self._client = genai.Client(api_key=config.api_key)

    async def generate(
        self,
        request: ProviderRequest,
        cancel_event: asyncio.Event | None = None,
    ) -> ProviderResponse:
        check_cancelled(cancel_event)

        contents = _to_gemini_contents(request.input)
        tools = _to_gemini_tools(request.tools)

        config = types.GenerateContentConfig(
            system_instruction=request.instructions,
            tools=tools,
        )
        if request.temperature is not None:
            config.temperature = request.temperature
        if request.max_tokens is not None:
            config.max_output_tokens = request.max_tokens

        response = await self._client.aio.models.generate_content(
            model=request.model,
            contents=contents,
            config=config,
        )

        output = _from_gemini_response(response)
        usage = _extract_usage(response)

        return ProviderResponse(
            id=f"gemini-{id(response)}",
            model=request.model,
            output=output,
            finish_reason="tool_calls" if _has_function_calls(output) else "stop",
            usage=usage,
        )

    async def stream(
        self,
        request: ProviderRequest,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[ProviderStreamEvent]:
        check_cancelled(cancel_event)

        contents = _to_gemini_contents(request.input)
        tools = _to_gemini_tools(request.tools)

        config = types.GenerateContentConfig(
            system_instruction=request.instructions,
            tools=tools,
        )
        if request.temperature is not None:
            config.temperature = request.temperature
        if request.max_tokens is not None:
            config.max_output_tokens = request.max_tokens

        accumulated_text = ""
        accumulated_output: list[ProviderOutputItem] = []

        try:
            response_stream = await self._client.aio.models.generate_content_stream(
                model=request.model,
                contents=contents,
                config=config,
            )

            async for chunk in response_stream:
                for candidate in chunk.candidates or []:
                    if not candidate.content or not candidate.content.parts:
                        continue
                    for part in candidate.content.parts:
                        if part.text:
                            accumulated_text += part.text
                            yield TextDeltaEvent(delta=part.text)
                        elif part.function_call:
                            fc = part.function_call
                            call_id = f"call_{fc.name}_{id(part)}"
                            args = dict(fc.args) if fc.args else {}
                            yield FunctionCallDoneEvent(
                                call_id=call_id,
                                name=fc.name,
                                arguments=args,
                            )
                            accumulated_output.append(
                                ProviderFunctionCallOutput(
                                    call_id=call_id,
                                    name=fc.name,
                                    arguments=args,
                                )
                            )
        except Exception as e:
            yield ErrorEvent(error=str(e))
            return

        if accumulated_text:
            yield TextDoneEvent(text=accumulated_text)
            accumulated_output.insert(0, ProviderTextOutput(text=accumulated_text))

        yield DoneEvent(
            response=ProviderResponse(
                id=f"gemini-stream-{id(response_stream)}",
                model=request.model,
                output=accumulated_output,
                finish_reason="tool_calls"
                if _has_function_calls(accumulated_output)
                else "stop",
                usage=None,
            )
        )


def create_gemini_provider(config: GeminiConfig) -> GeminiProvider:
    return GeminiProvider(config)
