"""Agent runner — non-blocking execution with resume support."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator

from ..config import get_model_definition
from ..domain.agent import (
    Agent,
    add_usage,
    cancel_agent,
    complete_agent,
    fail_agent,
    increment_turn,
    start_agent,
    wait_for_many,
    deliver_one,
)
from ..domain.item import (
    FunctionCallInput,
    FunctionCallOutputInput,
    Item,
    MessageInput,
    ReasoningInput,
)
from ..domain.session import Session
from ..domain.types import (
    AgentId,
    AgentStatus,
    CallId,
    TokenUsage,
    TraceId,
    WaitingFor,
)
from ..events.types import (
    AgentCancelledEvent,
    AgentCompletedEvent,
    AgentFailedEvent,
    AgentStartedEvent,
    AgentWaitingEvent,
    GenerationCompletedEvent,
    ToolCalledEvent,
    ToolCompletedEvent,
    ToolFailedEvent,
    TurnCompletedEvent,
    TurnStartedEvent,
    create_event_context,
)
from ..providers.protocol import (
    ProviderFunctionCallInput,
    ProviderFunctionResultInput,
    ProviderInputItem,
    ProviderMessageInput,
    ProviderOutputItem,
    ProviderRequest,
    ProviderResponse,
)
from ..tools.protocol import ToolResult, ToolResultOk
from ..utils.pruning import needs_pruning, prune_conversation
from .context import ExecutionContext, RuntimeContext, create_execution_context

logger = logging.getLogger(__name__)

MAX_AGENT_DEPTH = 5


def _truncate(s: str, max_len: int = 200) -> str:
    return s[:max_len] + "..." if len(s) > max_len else s


# ─── Result types ───────────────────────────────────────────────────────────


@dataclass
class RunResultOk:
    ok: bool = True
    status: str = "completed"  # "completed" | "waiting"
    agent: Agent | None = None
    items: list[Item] | None = None
    waiting_for: list[WaitingFor] | None = None


@dataclass
class RunResultErr:
    ok: bool = False
    status: str = "failed"  # "failed" | "cancelled"
    error: str = ""


RunResult = RunResultOk | RunResultErr


@dataclass
class _TurnContinue:
    agent: Agent
    usage: TokenUsage | None = None


@dataclass
class _TurnDone:
    agent: Agent
    usage: TokenUsage | None = None
    waiting: list[WaitingFor] | None = None


@dataclass
class _TurnError:
    error: str


_TurnResult = _TurnContinue | _TurnDone | _TurnError


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _make_ctx(exec: ExecutionContext, agent: Agent):
    return create_event_context(
        trace_id=exec.trace_id,
        session_id=agent.session_id,
        agent_id=agent.id,
        root_agent_id=exec.root_agent_id,
        depth=exec.depth,
        parent_agent_id=exec.parent_agent_id,
    )


def _map_items_to_provider_input(items: list[Item]) -> list[ProviderInputItem]:
    result: list[ProviderInputItem] = []
    for item in items:
        if item.type == "message":
            result.append(ProviderMessageInput(
                role=item.role,
                content=item.content,
            ))
        elif item.type == "function_call":
            result.append(ProviderFunctionCallInput(
                call_id=item.call_id,
                name=item.name,
                arguments=item.arguments,
            ))
        elif item.type == "function_call_output":
            # Find the matching function_call to get the name
            call_name = ""
            for i in items:
                if i.type == "function_call" and i.call_id == item.call_id:
                    call_name = i.name
                    break
            result.append(ProviderFunctionResultInput(
                call_id=item.call_id,
                name=call_name,
                output=item.output,
            ))
        # Skip reasoning items
    return result


async def _store_provider_output(
    agent_id: AgentId,
    output: list[ProviderOutputItem],
    runtime: RuntimeContext,
    turn_number: int | None = None,
) -> list[Item]:
    stored: list[Item] = []

    # Collect text parts for assistant message
    text_parts = [o for o in output if o.type == "text"]
    if text_parts:
        content = "".join(t.text for t in text_parts)
        item = await runtime.repositories.items.create(agent_id, MessageInput(
            role="assistant",
            content=content,
            turn_number=turn_number,
        ))
        stored.append(item)

    # Store function calls and reasoning
    for o in output:
        if o.type == "function_call":
            item = await runtime.repositories.items.create(agent_id, FunctionCallInput(
                call_id=CallId(o.call_id),
                name=o.name,
                arguments=o.arguments,
                turn_number=turn_number,
            ))
            stored.append(item)
        elif o.type == "reasoning":
            item = await runtime.repositories.items.create(agent_id, ReasoningInput(
                summary=o.text,
                turn_number=turn_number,
            ))
            stored.append(item)

    return stored


def _extract_agent_result(items: list[Item]) -> str:
    assistant_msgs = [
        i for i in items if i.type == "message" and i.role == "assistant"
    ]
    if not assistant_msgs:
        return "(no output)"
    last = assistant_msgs[-1]
    if isinstance(last.content, str):
        return last.content
    return "".join(
        p.text for p in last.content if p.type == "text"
    )


# ─── Turn preparation ───────────────────────────────────────────────────────


async def _prepare_turn_input(
    agent: Agent,
    runtime: RuntimeContext,
    exec: ExecutionContext,
    session: Session,
):
    resolved = runtime.providers.resolve(agent.config.model)
    if not resolved:
        return None, f"Unknown model or provider: {agent.config.model}"

    provider, model = resolved
    model_def = get_model_definition(model)

    items = await runtime.repositories.items.list_by_agent(agent.id)

    pruned_items = items
    if needs_pruning(items, agent.task, model_def.context_window, model_def.pruning.threshold):
        prune_result = prune_conversation(
            items, agent.task, model_def.context_window, model_def.pruning,
        )
        logger.info(
            "context pruned: agent=%s dropped=%d truncated=%d tokens=%d",
            agent.id, prune_result.dropped_count,
            prune_result.truncated_count, prune_result.estimated_tokens,
        )
        pruned_items = prune_result.items

    inp = _map_items_to_provider_input(pruned_items)

    if session.summary:
        inp.insert(0, ProviderMessageInput(
            role="system",
            content=f"[Context Summary — Earlier conversation was compacted]\n\n{session.summary}",
        ))

    return (provider, model, inp, session), None


# ─── Handle turn response ───────────────────────────────────────────────────


async def _handle_turn_response(
    response: ProviderResponse,
    agent: Agent,
    runtime: RuntimeContext,
    exec: ExecutionContext,
    turn_number: int,
    cancel_event: asyncio.Event | None = None,
) -> _TurnResult:
    usage = TokenUsage(
        input_tokens=response.usage.input_tokens if response.usage else 0,
        output_tokens=response.usage.output_tokens if response.usage else 0,
        total_tokens=response.usage.total_tokens if response.usage else 0,
        cached_tokens=response.usage.cached_tokens if response.usage else 0,
    ) if response.usage else None

    await _store_provider_output(agent.id, response.output, runtime, turn_number)

    function_calls = [o for o in response.output if o.type == "function_call"]

    if not function_calls:
        result = complete_agent(agent, response.output)
        if not result.ok:
            return _TurnError(error=result.error)
        return _TurnDone(agent=result.agent, usage=usage)

    waiting_for: list[WaitingFor] = []
    has_sync_tools = False

    for fc in function_calls:
        tool = runtime.tools.get(fc.name)

        if not tool:
            # Unknown tool — defer
            waiting_for.append(WaitingFor(
                call_id=CallId(fc.call_id),
                type="tool",
                name=fc.name,
            ))
            continue

        if tool.type == "human":
            question = fc.arguments.get("question", tool.definition.description)
            waiting_for.append(WaitingFor(
                call_id=CallId(fc.call_id),
                type="human",
                name=fc.name,
                description=question if isinstance(question, str) else tool.definition.description,
            ))
            continue

        if tool.type == "sync":
            ctx = _make_ctx(exec, agent)
            runtime.events.emit(ToolCalledEvent(
                ctx=ctx, call_id=CallId(fc.call_id), name=fc.name, arguments=fc.arguments,
            ))
            start = time.time()
            result = await runtime.tools.execute(fc.name, fc.arguments)
            ms = int((time.time() - start) * 1000)
            output = result.output if result.ok else result.error
            logger.info("tool %s: ok=%s ms=%d output=%s", fc.name, result.ok, ms, _truncate(output))

            await runtime.repositories.items.create(agent.id, FunctionCallOutputInput(
                call_id=CallId(fc.call_id),
                output=output,
                is_error=not result.ok,
                turn_number=turn_number,
            ))

            if result.ok:
                runtime.events.emit(ToolCompletedEvent(
                    ctx=ctx, call_id=CallId(fc.call_id), name=fc.name,
                    arguments=fc.arguments, output=_truncate(output, 1000),
                    duration_ms=ms, start_time=start,
                ))
            else:
                runtime.events.emit(ToolFailedEvent(
                    ctx=ctx, call_id=CallId(fc.call_id), name=fc.name,
                    arguments=fc.arguments, error=output,
                    duration_ms=ms, start_time=start,
                ))
            has_sync_tools = True
            continue

        # Async / agent / unknown tool type: defer
        waiting_for.append(WaitingFor(
            call_id=CallId(fc.call_id),
            type="tool",
            name=fc.name,
            description=tool.definition.description,
        ))

    if waiting_for:
        return _TurnDone(agent=agent, usage=usage, waiting=waiting_for)

    return _TurnContinue(agent=agent, usage=usage)


# ─── Execute turn ───────────────────────────────────────────────────────────


async def _execute_turn(
    agent: Agent,
    runtime: RuntimeContext,
    exec: ExecutionContext,
    session: Session,
    cancel_event: asyncio.Event | None = None,
) -> _TurnResult:
    if cancel_event and cancel_event.is_set():
        return _TurnError(error="Operation cancelled")

    prepared, err = await _prepare_turn_input(agent, runtime, exec, session)
    if err:
        return _TurnError(error=err)

    provider, model, inp, session = prepared
    gen_start = time.time()

    response = await provider.generate(ProviderRequest(
        model=model,
        instructions=agent.task,
        input=inp,
        tools=[t.model_dump() for t in (agent.config.tools or [])],
        temperature=agent.config.temperature,
        max_tokens=agent.config.max_tokens,
    ))

    gen_ms = int((time.time() - gen_start) * 1000)
    ctx = _make_ctx(exec, agent)
    runtime.events.emit(GenerationCompletedEvent(
        ctx=ctx,
        model=model,
        instructions=agent.task,
        input=[],
        output=None,
        usage=response.usage,
        duration_ms=gen_ms,
        start_time=gen_start,
    ))

    return await _handle_turn_response(
        response, agent, runtime, exec, agent.turn_count, cancel_event,
    )


# ─── Main agent loop ────────────────────────────────────────────────────────


async def run_agent(
    agent_id: AgentId,
    runtime: RuntimeContext,
    max_turns: int = 10,
    cancel_event: asyncio.Event | None = None,
    execution: ExecutionContext | None = None,
) -> RunResult:
    if cancel_event and cancel_event.is_set():
        return RunResultErr(status="cancelled", error="Operation cancelled")

    agent = await runtime.repositories.agents.get_by_id(agent_id)
    if not agent:
        return RunResultErr(error=f"Agent not found: {agent_id}")

    session = await runtime.repositories.sessions.get_by_id(agent.session_id)
    if not session:
        return RunResultErr(error=f"Session not found: {agent.session_id}")

    exec = execution or create_execution_context(
        trace_id=TraceId(str(uuid.uuid4())),
        root_agent_id=agent.root_agent_id,
        parent_agent_id=agent.parent_id,
        depth=agent.depth,
    )

    # Start agent if pending
    if agent.status == AgentStatus.PENDING:
        start_result = start_agent(agent, exec.trace_id)
        if not start_result.ok:
            return RunResultErr(error=start_result.error)
        agent = await runtime.repositories.agents.update(start_result.agent)
        runtime.events.emit(AgentStartedEvent(
            ctx=_make_ctx(exec, agent),
            model=agent.config.model,
            task=agent.task,
            agent_name=exec.agent_name,
            user_id=exec.user_id,
            user_input=exec.user_input,
        ))

    if agent.status == AgentStatus.WAITING:
        return RunResultOk(status="waiting", agent=agent, waiting_for=agent.waiting_for)

    try:
        while agent.status == AgentStatus.RUNNING and agent.turn_count < max_turns:
            if cancel_event and cancel_event.is_set():
                agent = cancel_agent(agent)
                await runtime.repositories.agents.update(agent)
                runtime.events.emit(AgentCancelledEvent(ctx=_make_ctx(exec, agent)))
                return RunResultErr(status="cancelled", error="Operation cancelled")

            runtime.events.emit(TurnStartedEvent(
                ctx=_make_ctx(exec, agent), turn_count=agent.turn_count,
            ))

            turn_result = await _execute_turn(agent, runtime, exec, session, cancel_event)

            # Handle error
            if isinstance(turn_result, _TurnError):
                agent = fail_agent(agent, turn_result.error)
                await runtime.repositories.agents.update(agent)
                runtime.events.emit(AgentFailedEvent(
                    ctx=_make_ctx(exec, agent), error=turn_result.error,
                ))
                return RunResultErr(error=turn_result.error)

            # Accumulate usage and increment turn
            updated_agent = turn_result.agent
            if turn_result.usage:
                updated_agent = add_usage(updated_agent, turn_result.usage)
            agent = increment_turn(updated_agent)
            await runtime.repositories.agents.update(agent)

            runtime.events.emit(TurnCompletedEvent(
                ctx=_make_ctx(exec, agent),
                turn_count=agent.turn_count,
                usage=turn_result.usage,
            ))

            # Handle waiting
            if isinstance(turn_result, _TurnDone) and turn_result.waiting:
                wait_result = wait_for_many(agent, turn_result.waiting)
                if not wait_result.ok:
                    return RunResultErr(error=wait_result.error)
                agent = await runtime.repositories.agents.update(wait_result.agent)
                runtime.events.emit(AgentWaitingEvent(
                    ctx=_make_ctx(exec, agent), waiting_for=turn_result.waiting,
                ))
                return RunResultOk(status="waiting", agent=agent, waiting_for=turn_result.waiting)

            # Done (no more turns needed)
            if isinstance(turn_result, _TurnDone):
                break

        # Completed
        items = await runtime.repositories.items.list_by_agent(agent_id)
        result_text = _extract_agent_result(items)
        duration_ms = int(
            (time.time() - agent.started_at.timestamp()) * 1000
        ) if agent.started_at else 0

        runtime.events.emit(AgentCompletedEvent(
            ctx=_make_ctx(exec, agent),
            duration_ms=duration_ms,
            usage=agent.usage,
            result=result_text,
        ))

        return RunResultOk(status="completed", agent=agent, items=items)

    except asyncio.CancelledError:
        agent = cancel_agent(agent)
        await runtime.repositories.agents.update(agent)
        runtime.events.emit(AgentCancelledEvent(ctx=_make_ctx(exec, agent)))
        return RunResultErr(status="cancelled", error="Operation cancelled")


# ─── Deliver result to waiting agent ────────────────────────────────────────


async def deliver_result(
    agent_id: AgentId,
    call_id: CallId,
    result: ToolResult,
    runtime: RuntimeContext,
    execution: ExecutionContext | None = None,
) -> RunResult:
    agent = await runtime.repositories.agents.get_by_id(agent_id)
    if not agent:
        return RunResultErr(error=f"Agent not found: {agent_id}")

    if agent.status != AgentStatus.WAITING:
        return RunResultErr(error=f"Agent not waiting: {agent.status}")

    output = result.output if isinstance(result, ToolResultOk) else result.error
    is_error = not result.ok

    await runtime.repositories.items.create(agent.id, FunctionCallOutputInput(
        call_id=call_id,
        output=output,
        is_error=is_error,
    ))

    deliver_res = deliver_one(agent, call_id)
    if not deliver_res.ok:
        return RunResultErr(error=deliver_res.error)
    agent = await runtime.repositories.agents.update(deliver_res.agent)

    exec = execution or create_execution_context(
        trace_id=TraceId(str(uuid.uuid4())),
        root_agent_id=agent.root_agent_id,
        parent_agent_id=agent.parent_id,
        depth=agent.depth,
    )

    # If still waiting, return
    if agent.waiting_for:
        return RunResultOk(status="waiting", agent=agent, waiting_for=agent.waiting_for)

    # All delivered, continue execution
    return await run_agent(agent_id, runtime, execution=exec)


# ─── Streaming agent loop ─────────────────────────────────────────────────


async def run_agent_stream(
    agent_id: AgentId,
    runtime: RuntimeContext,
    max_turns: int = 10,
    cancel_event: asyncio.Event | None = None,
    execution: ExecutionContext | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Stream agent execution, yielding SSE-friendly event dicts."""

    agent = await runtime.repositories.agents.get_by_id(agent_id)
    if not agent:
        yield {"event": "error", "data": {"error": f"Agent not found: {agent_id}"}}
        return

    session = await runtime.repositories.sessions.get_by_id(agent.session_id)
    if not session:
        yield {"event": "error", "data": {"error": f"Session not found: {agent.session_id}"}}
        return

    exec = execution or create_execution_context(
        trace_id=TraceId(str(uuid.uuid4())),
        root_agent_id=agent.root_agent_id,
        parent_agent_id=agent.parent_id,
        depth=agent.depth,
    )

    # Start agent if pending
    if agent.status == AgentStatus.PENDING:
        start_result = start_agent(agent, exec.trace_id)
        if not start_result.ok:
            yield {"event": "error", "data": {"error": start_result.error}}
            return
        agent = await runtime.repositories.agents.update(start_result.agent)
        runtime.events.emit(AgentStartedEvent(
            ctx=_make_ctx(exec, agent),
            model=agent.config.model, task=agent.task,
            agent_name=exec.agent_name, user_id=exec.user_id,
            user_input=exec.user_input,
        ))

    yield {"event": "agent.started", "data": {
        "agent_id": str(agent.id), "session_id": str(agent.session_id),
    }}

    if agent.status == AgentStatus.WAITING:
        yield {"event": "agent.waiting", "data": {
            "agent_id": str(agent.id),
            "waiting_for": [w.model_dump() for w in agent.waiting_for],
        }}
        return

    try:
        while agent.status == AgentStatus.RUNNING and agent.turn_count < max_turns:
            if cancel_event and cancel_event.is_set():
                agent = cancel_agent(agent)
                await runtime.repositories.agents.update(agent)
                runtime.events.emit(AgentCancelledEvent(ctx=_make_ctx(exec, agent)))
                yield {"event": "error", "data": {"error": "Operation cancelled"}}
                return

            runtime.events.emit(TurnStartedEvent(
                ctx=_make_ctx(exec, agent), turn_count=agent.turn_count,
            ))

            # Prepare turn input
            prepared, err = await _prepare_turn_input(agent, runtime, exec, session)
            if err:
                agent = fail_agent(agent, err)
                await runtime.repositories.agents.update(agent)
                runtime.events.emit(AgentFailedEvent(
                    ctx=_make_ctx(exec, agent), error=err,
                ))
                yield {"event": "error", "data": {"error": err}}
                return

            provider, model, inp, _sess = prepared

            # Stream from provider
            request = ProviderRequest(
                model=model,
                instructions=agent.task,
                input=inp,
                tools=[t.model_dump() for t in (agent.config.tools or [])],
                temperature=agent.config.temperature,
                max_tokens=agent.config.max_tokens,
                stream=True,
            )

            gen_start = time.time()
            accumulated_response = None
            stream_error = None

            async for event in provider.stream(request):
                match event.type:
                    case "text_delta":
                        yield {"event": "text.delta", "data": {"delta": event.delta}}
                    case "text_done":
                        yield {"event": "text.done", "data": {"text": event.text}}
                    case "function_call_delta":
                        yield {"event": "function_call.delta", "data": {
                            "call_id": event.call_id, "name": event.name,
                            "arguments_delta": event.arguments_delta,
                        }}
                    case "function_call_done":
                        yield {"event": "function_call.done", "data": {
                            "call_id": event.call_id, "name": event.name,
                            "arguments": event.arguments,
                        }}
                    case "reasoning_delta":
                        yield {"event": "reasoning.delta", "data": {"delta": event.delta}}
                    case "reasoning_done":
                        yield {"event": "reasoning.done", "data": {"text": event.text}}
                    case "done":
                        accumulated_response = event.response
                    case "error":
                        stream_error = event.error
                        break

            if stream_error:
                agent = fail_agent(agent, stream_error)
                await runtime.repositories.agents.update(agent)
                runtime.events.emit(AgentFailedEvent(
                    ctx=_make_ctx(exec, agent), error=stream_error,
                ))
                yield {"event": "error", "data": {"error": stream_error}}
                return

            if not accumulated_response:
                err_msg = "No response received from provider"
                agent = fail_agent(agent, err_msg)
                await runtime.repositories.agents.update(agent)
                yield {"event": "error", "data": {"error": err_msg}}
                return

            gen_ms = int((time.time() - gen_start) * 1000)
            ctx = _make_ctx(exec, agent)
            runtime.events.emit(GenerationCompletedEvent(
                ctx=ctx, model=model, instructions=agent.task,
                input=[], output=None, usage=accumulated_response.usage,
                duration_ms=gen_ms, start_time=gen_start,
            ))

            # Handle turn response (store items, process tools)
            turn_result = await _handle_turn_response(
                accumulated_response, agent, runtime, exec, agent.turn_count, cancel_event,
            )

            if isinstance(turn_result, _TurnError):
                agent = fail_agent(agent, turn_result.error)
                await runtime.repositories.agents.update(agent)
                runtime.events.emit(AgentFailedEvent(
                    ctx=_make_ctx(exec, agent), error=turn_result.error,
                ))
                yield {"event": "error", "data": {"error": turn_result.error}}
                return

            # Accumulate usage and increment turn
            updated_agent = turn_result.agent
            if turn_result.usage:
                updated_agent = add_usage(updated_agent, turn_result.usage)
            agent = increment_turn(updated_agent)
            await runtime.repositories.agents.update(agent)

            runtime.events.emit(TurnCompletedEvent(
                ctx=_make_ctx(exec, agent),
                turn_count=agent.turn_count,
                usage=turn_result.usage,
            ))

            # Handle waiting
            if isinstance(turn_result, _TurnDone) and turn_result.waiting:
                wait_result = wait_for_many(agent, turn_result.waiting)
                if not wait_result.ok:
                    yield {"event": "error", "data": {"error": wait_result.error}}
                    return
                agent = await runtime.repositories.agents.update(wait_result.agent)
                runtime.events.emit(AgentWaitingEvent(
                    ctx=_make_ctx(exec, agent), waiting_for=turn_result.waiting,
                ))
                yield {"event": "agent.waiting", "data": {
                    "agent_id": str(agent.id),
                    "waiting_for": [w.model_dump() for w in turn_result.waiting],
                }}
                return

            # Done (no more turns needed)
            if isinstance(turn_result, _TurnDone):
                break

        # Completed
        items = await runtime.repositories.items.list_by_agent(agent_id)
        result_text = _extract_agent_result(items)
        duration_ms = int(
            (time.time() - agent.started_at.timestamp()) * 1000
        ) if agent.started_at else 0

        runtime.events.emit(AgentCompletedEvent(
            ctx=_make_ctx(exec, agent),
            duration_ms=duration_ms,
            usage=agent.usage,
            result=result_text,
        ))

        yield {"event": "agent.completed", "data": {
            "agent_id": str(agent.id),
            "session_id": str(agent.session_id),
            "status": "completed",
            "usage": agent.usage.model_dump() if agent.usage else None,
        }}

    except asyncio.CancelledError:
        agent = cancel_agent(agent)
        await runtime.repositories.agents.update(agent)
        runtime.events.emit(AgentCancelledEvent(ctx=_make_ctx(exec, agent)))
        yield {"event": "error", "data": {"error": "Operation cancelled"}}
