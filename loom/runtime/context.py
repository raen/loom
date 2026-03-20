"""Runtime context — dependencies for agent execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..domain.types import AgentId, TraceId
from ..events.emitter import AgentEventEmitter
from ..providers.registry import ProviderRegistry
from ..repositories.protocol import Repositories
from ..tools.registry import ToolRegistry

if TYPE_CHECKING:
    from ..mcp.client import McpManager


@dataclass
class RuntimeContext:
    events: AgentEventEmitter
    repositories: Repositories
    tools: ToolRegistry
    providers: ProviderRegistry
    mcp: McpManager | None = None


@dataclass
class ExecutionContext:
    trace_id: TraceId
    root_agent_id: AgentId
    parent_agent_id: AgentId | None = None
    depth: int = 0
    user_id: str | None = None
    user_input: Any | None = None
    agent_name: str | None = None


def create_runtime_context(
    events: AgentEventEmitter,
    repositories: Repositories,
    tools: ToolRegistry,
    providers: ProviderRegistry,
    mcp: McpManager | None = None,
) -> RuntimeContext:
    return RuntimeContext(
        events=events,
        repositories=repositories,
        tools=tools,
        providers=providers,
        mcp=mcp,
    )


def create_execution_context(
    trace_id: TraceId,
    root_agent_id: AgentId,
    parent_agent_id: AgentId | None = None,
    depth: int = 0,
) -> ExecutionContext:
    return ExecutionContext(
        trace_id=trace_id,
        root_agent_id=root_agent_id,
        parent_agent_id=parent_agent_id,
        depth=depth,
    )
