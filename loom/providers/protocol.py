"""Provider abstraction for LLM APIs."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from ..domain.types import Content


# Request types
class ProviderMessageInput(BaseModel):
    type: Literal["message"] = "message"
    role: Literal["user", "assistant", "system"]
    content: Content


class ProviderFunctionCallInput(BaseModel):
    type: Literal["function_call"] = "function_call"
    call_id: str
    name: str
    arguments: dict[str, Any]


class ProviderFunctionResultInput(BaseModel):
    type: Literal["function_result"] = "function_result"
    call_id: str
    name: str
    output: str


class ProviderReasoningInput(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    text: str
    signature: str | None = None
    provider: str | None = None


ProviderInputItem = (
    ProviderMessageInput
    | ProviderFunctionCallInput
    | ProviderFunctionResultInput
    | ProviderReasoningInput
)


class ProviderRequest(BaseModel):
    model: str
    instructions: str | None = None
    input: list[ProviderInputItem]
    tools: list[Any] | None = None
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    # cancel_event not serializable — passed separately


# Response types
class ProviderUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


FinishReason = Literal["stop", "tool_calls", "length", "content_filter", "error"]


class ProviderTextOutput(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ProviderFunctionCallOutput(BaseModel):
    type: Literal["function_call"] = "function_call"
    call_id: str
    name: str
    arguments: dict[str, Any]


class ProviderReasoningOutput(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    text: str
    signature: str | None = None
    provider: str | None = None


ProviderOutputItem = ProviderTextOutput | ProviderFunctionCallOutput | ProviderReasoningOutput


class ProviderResponse(BaseModel):
    id: str
    model: str
    output: list[ProviderOutputItem]
    usage: ProviderUsage | None = None
    finish_reason: FinishReason | None = None


# Stream events
class TextDeltaEvent(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class TextDoneEvent(BaseModel):
    type: Literal["text_done"] = "text_done"
    text: str


class FunctionCallDeltaEvent(BaseModel):
    type: Literal["function_call_delta"] = "function_call_delta"
    call_id: str
    name: str
    arguments_delta: str


class FunctionCallDoneEvent(BaseModel):
    type: Literal["function_call_done"] = "function_call_done"
    call_id: str
    name: str
    arguments: dict[str, Any]


class ReasoningDeltaEvent(BaseModel):
    type: Literal["reasoning_delta"] = "reasoning_delta"
    delta: str


class ReasoningDoneEvent(BaseModel):
    type: Literal["reasoning_done"] = "reasoning_done"
    text: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    response: ProviderResponse


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    error: str
    code: str | None = None


ProviderStreamEvent = (
    TextDeltaEvent
    | TextDoneEvent
    | FunctionCallDeltaEvent
    | FunctionCallDoneEvent
    | ReasoningDeltaEvent
    | ReasoningDoneEvent
    | DoneEvent
    | ErrorEvent
)


@runtime_checkable
class Provider(Protocol):
    name: str

    async def generate(self, request: ProviderRequest) -> ProviderResponse: ...
    def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderStreamEvent]: ...


def is_cancelled(cancel_event: asyncio.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def check_cancelled(cancel_event: asyncio.Event | None) -> None:
    if is_cancelled(cancel_event):
        raise asyncio.CancelledError("Operation cancelled")
