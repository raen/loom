"""Agent — runtime instance with hierarchy and waiting support."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from .types import (
    AgentId, AgentStatus, CallId, SessionId, TraceId,
    TokenUsage, WaitingFor,
)


class FunctionTool(BaseModel):
    type: str = "function"
    name: str
    description: str
    parameters: dict[str, Any]


class WebSearchTool(BaseModel):
    type: str = "web_search"


ToolDefinition = FunctionTool | WebSearchTool


class AgentConfig(BaseModel):
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[ToolDefinition] | None = None


class Agent(BaseModel, frozen=True):
    id: AgentId
    session_id: SessionId
    trace_id: TraceId | None = None

    # Hierarchy
    root_agent_id: AgentId
    parent_id: AgentId | None = None
    source_call_id: CallId | None = None
    depth: int = 0

    task: str
    config: AgentConfig

    status: AgentStatus = AgentStatus.PENDING
    waiting_for: list[WaitingFor] = Field(default_factory=list)
    result: Any | None = None
    error: str | None = None
    turn_count: int = 0

    usage: TokenUsage | None = None

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    completed_at: datetime | None = None


class CreateAgentInput(BaseModel):
    session_id: SessionId
    trace_id: TraceId | None = None
    root_agent_id: AgentId | None = None
    parent_id: AgentId | None = None
    source_call_id: CallId | None = None
    depth: int = 0
    task: str
    config: AgentConfig


def create_agent(id: AgentId, inp: CreateAgentInput) -> Agent:
    return Agent(
        id=id,
        session_id=inp.session_id,
        trace_id=inp.trace_id,
        root_agent_id=inp.root_agent_id or id,
        parent_id=inp.parent_id,
        source_call_id=inp.source_call_id,
        depth=inp.depth,
        task=inp.task,
        config=inp.config,
    )


# State transitions

class TransitionResult(BaseModel):
    ok: bool
    agent: Agent | None = None
    error: str | None = None


def _ok(agent: Agent) -> TransitionResult:
    return TransitionResult(ok=True, agent=agent)


def _err(msg: str) -> TransitionResult:
    return TransitionResult(ok=False, error=msg)


def start_agent(agent: Agent, trace_id: TraceId | None = None) -> TransitionResult:
    if agent.status != AgentStatus.PENDING:
        return _err(f"Cannot start agent in status: {agent.status}")
    return _ok(agent.model_copy(update={
        "status": AgentStatus.RUNNING,
        "started_at": datetime.now(timezone.utc),
        "trace_id": agent.trace_id or trace_id,
    }))


def prepare_agent_for_next_turn(agent: Agent) -> TransitionResult:
    if agent.status == AgentStatus.RUNNING:
        return _err("Session is already running.")
    if agent.status == AgentStatus.WAITING:
        return _err("Session is waiting for a tool or human response.")
    if agent.status == AgentStatus.PENDING:
        return _ok(agent)
    return _ok(agent.model_copy(update={
        "status": AgentStatus.PENDING,
        "waiting_for": [],
        "result": None,
        "error": None,
        "started_at": None,
        "completed_at": None,
    }))


def wait_for_many(agent: Agent, waiting: list[WaitingFor]) -> TransitionResult:
    if agent.status != AgentStatus.RUNNING:
        return _err(f"Cannot wait agent in status: {agent.status}")
    return _ok(agent.model_copy(update={
        "status": AgentStatus.WAITING,
        "waiting_for": waiting,
    }))


def deliver_one(agent: Agent, call_id: CallId) -> TransitionResult:
    if agent.status != AgentStatus.WAITING:
        return _err(f"Cannot deliver to agent in status: {agent.status}")
    remaining = [w for w in agent.waiting_for if w.call_id != call_id]
    if len(remaining) == len(agent.waiting_for):
        return _err(f"Agent not waiting for callId: {call_id}")
    new_status = AgentStatus.RUNNING if len(remaining) == 0 else AgentStatus.WAITING
    return _ok(agent.model_copy(update={
        "status": new_status,
        "waiting_for": remaining,
    }))


def is_wait_complete(agent: Agent) -> bool:
    return agent.status == AgentStatus.WAITING and len(agent.waiting_for) == 0


def complete_agent(agent: Agent, result: Any) -> TransitionResult:
    if agent.status != AgentStatus.RUNNING:
        return _err(f"Cannot complete agent in status: {agent.status}")
    return _ok(agent.model_copy(update={
        "status": AgentStatus.COMPLETED,
        "result": result,
        "completed_at": datetime.now(timezone.utc),
    }))


def fail_agent(agent: Agent, error: str) -> Agent:
    return agent.model_copy(update={
        "status": AgentStatus.FAILED,
        "error": error,
        "completed_at": datetime.now(timezone.utc),
    })


def cancel_agent(agent: Agent) -> Agent:
    return agent.model_copy(update={
        "status": AgentStatus.CANCELLED,
        "completed_at": datetime.now(timezone.utc),
    })


def increment_turn(agent: Agent) -> Agent:
    return agent.model_copy(update={"turn_count": agent.turn_count + 1})


def add_usage(agent: Agent, usage: TokenUsage) -> Agent:
    current = agent.usage or TokenUsage()
    return agent.model_copy(update={
        "usage": TokenUsage(
            input_tokens=current.input_tokens + usage.input_tokens,
            output_tokens=current.output_tokens + usage.output_tokens,
            total_tokens=current.total_tokens + usage.total_tokens,
            cached_tokens=current.cached_tokens + usage.cached_tokens,
        ),
    })
