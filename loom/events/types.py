"""Event types with rich context for observability."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..domain.types import (
    AgentId, BatchId, CallId, SessionId, TokenUsage, TraceId, WaitingFor,
)


class EventContext(BaseModel):
    trace_id: TraceId
    timestamp: float = Field(default_factory=time.time)
    session_id: SessionId
    agent_id: AgentId
    root_agent_id: AgentId
    parent_agent_id: AgentId | None = None
    depth: int = 0
    batch_id: BatchId | None = None


def create_event_context(
    trace_id: TraceId,
    session_id: SessionId,
    agent_id: AgentId,
    root_agent_id: AgentId,
    depth: int = 0,
    parent_agent_id: AgentId | None = None,
    batch_id: BatchId | None = None,
) -> EventContext:
    return EventContext(
        trace_id=trace_id,
        session_id=session_id,
        agent_id=agent_id,
        root_agent_id=root_agent_id,
        parent_agent_id=parent_agent_id,
        depth=depth,
        batch_id=batch_id,
    )


# ─── Event variants ─────────────────────────────────────────────────────────

class AgentStartedEvent(BaseModel):
    type: Literal["agent.started"] = "agent.started"
    ctx: EventContext
    model: str
    task: str
    agent_name: str | None = None
    user_id: str | None = None
    user_input: Any | None = None


class AgentWaitingEvent(BaseModel):
    type: Literal["agent.waiting"] = "agent.waiting"
    ctx: EventContext
    waiting_for: list[WaitingFor]


class AgentResumedEvent(BaseModel):
    type: Literal["agent.resumed"] = "agent.resumed"
    ctx: EventContext
    delivered_call_id: CallId
    remaining: int


class AgentCompletedEvent(BaseModel):
    type: Literal["agent.completed"] = "agent.completed"
    ctx: EventContext
    duration_ms: int = 0
    usage: TokenUsage | None = None
    result: str | None = None


class AgentFailedEvent(BaseModel):
    type: Literal["agent.failed"] = "agent.failed"
    ctx: EventContext
    error: str


class AgentCancelledEvent(BaseModel):
    type: Literal["agent.cancelled"] = "agent.cancelled"
    ctx: EventContext


class TurnStartedEvent(BaseModel):
    type: Literal["turn.started"] = "turn.started"
    ctx: EventContext
    turn_count: int


class TurnCompletedEvent(BaseModel):
    type: Literal["turn.completed"] = "turn.completed"
    ctx: EventContext
    turn_count: int
    usage: TokenUsage | None = None


class GenerationCompletedEvent(BaseModel):
    type: Literal["generation.completed"] = "generation.completed"
    ctx: EventContext
    model: str
    instructions: str
    input: list[Any]
    output: Any
    usage: Any | None = None
    duration_ms: int = 0
    start_time: float = 0


class ToolCalledEvent(BaseModel):
    type: Literal["tool.called"] = "tool.called"
    ctx: EventContext
    call_id: CallId
    name: str
    arguments: dict[str, Any]


class ToolCompletedEvent(BaseModel):
    type: Literal["tool.completed"] = "tool.completed"
    ctx: EventContext
    call_id: CallId
    name: str
    arguments: dict[str, Any]
    output: str
    duration_ms: int = 0
    start_time: float = 0


class ToolFailedEvent(BaseModel):
    type: Literal["tool.failed"] = "tool.failed"
    ctx: EventContext
    call_id: CallId
    name: str
    arguments: dict[str, Any]
    error: str
    duration_ms: int = 0
    start_time: float = 0


AgentEvent = (
    AgentStartedEvent
    | AgentWaitingEvent
    | AgentResumedEvent
    | AgentCompletedEvent
    | AgentFailedEvent
    | AgentCancelledEvent
    | TurnStartedEvent
    | TurnCompletedEvent
    | GenerationCompletedEvent
    | ToolCalledEvent
    | ToolCompletedEvent
    | ToolFailedEvent
)

AgentEventType = str
