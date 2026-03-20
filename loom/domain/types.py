"""Core domain types."""

from __future__ import annotations

from enum import StrEnum
from typing import NewType

from pydantic import BaseModel

# IDs
UserId = NewType("UserId", str)
SessionId = NewType("SessionId", str)
AgentId = NewType("AgentId", str)
ItemId = NewType("ItemId", str)
CallId = NewType("CallId", str)
TraceId = NewType("TraceId", str)
BatchId = NewType("BatchId", str)


# Statuses
class SessionStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class AgentStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ItemType(StrEnum):
    MESSAGE = "message"
    FUNCTION_CALL = "function_call"
    FUNCTION_CALL_OUTPUT = "function_call_output"
    REASONING = "reasoning"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class WaitType(StrEnum):
    TOOL = "tool"
    AGENT = "agent"
    HUMAN = "human"


# Content
class TextPart(BaseModel):
    type: str = "text"
    text: str


class ImageDataPart(BaseModel):
    type: str = "image"
    data: str
    mime_type: str


class ImageUriPart(BaseModel):
    type: str = "image"
    uri: str
    mime_type: str


ContentPart = TextPart | ImageDataPart | ImageUriPart
Content = str | list[ContentPart]


# Waiting
class WaitingFor(BaseModel):
    call_id: CallId
    type: WaitType
    name: str
    description: str | None = None


# Usage tracking
class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
