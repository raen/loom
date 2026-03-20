"""Request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..domain.types import AgentId, AgentStatus, CallId, SessionId, WaitingFor


class ChatRequest(BaseModel):
    input: str | list[dict[str, Any]]
    agent: str = "alice"
    session_id: SessionId | None = None
    stream: bool = False


class DeliverRequest(BaseModel):
    call_id: CallId
    result: str
    is_error: bool = False


class OutputItem(BaseModel):
    type: str
    role: str | None = None
    content: Any | None = None
    call_id: str | None = None
    name: str | None = None
    arguments: dict[str, Any] | None = None
    output: str | None = None
    is_error: bool | None = None


class UsageResponse(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


class ChatResponse(BaseModel):
    agent_id: AgentId
    session_id: SessionId
    status: str
    output: list[OutputItem] = Field(default_factory=list)
    waiting_for: list[WaitingFor] | None = None
    usage: UsageResponse | None = None


class AgentStatusResponse(BaseModel):
    agent_id: AgentId
    session_id: SessionId
    status: AgentStatus
    turn_count: int
    waiting_for: list[WaitingFor] = Field(default_factory=list)
    output: list[OutputItem] = Field(default_factory=list)
    usage: UsageResponse | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
