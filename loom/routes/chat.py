"""Chat completions, delivery, and agent status routes."""

from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sse_starlette.sse import EventSourceResponse

from ..domain.agent import AgentConfig, CreateAgentInput
from ..domain.item import Item, MessageInput
from ..domain.types import AgentId, CallId, SessionId, TraceId, UserId
from ..middleware.auth import require_auth
from ..runtime.context import ExecutionContext, RuntimeContext, create_execution_context
from ..runtime.runner import (
    RunResultErr,
    RunResultOk,
    deliver_result,
    run_agent,
    run_agent_stream,
)
from ..tools.protocol import ToolResultErr as ToolErr
from ..tools.protocol import ToolResultOk as ToolOk
from .schemas import (
    AgentStatusResponse,
    ChatRequest,
    ChatResponse,
    DeliverRequest,
    OutputItem,
    UsageResponse,
)

router = APIRouter()


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _item_to_output(item: Item) -> OutputItem:
    match item.type:
        case "message":
            return OutputItem(type="message", role=item.role, content=item.content)
        case "function_call":
            return OutputItem(
                type="function_call",
                call_id=str(item.call_id),
                name=item.name,
                arguments=item.arguments,
            )
        case "function_call_output":
            return OutputItem(
                type="function_call_output",
                call_id=str(item.call_id),
                output=item.output,
                is_error=item.is_error,
            )
        case "reasoning":
            return OutputItem(type="reasoning", content=item.summary)
        case _:
            return OutputItem(type=item.type)


def _format_chat_response(
    agent_id: AgentId,
    session_id: SessionId,
    result: RunResultOk | RunResultErr,
    items: list[Item] | None = None,
) -> ChatResponse:
    if isinstance(result, RunResultErr):
        raise HTTPException(status_code=500, detail=result.error)

    all_items = items if items is not None else (result.items or [])
    output = [_item_to_output(item) for item in all_items]

    usage = None
    if result.agent and result.agent.usage:
        u = result.agent.usage
        usage = UsageResponse(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            total_tokens=u.total_tokens,
            cached_tokens=u.cached_tokens,
        )

    return ChatResponse(
        agent_id=result.agent.id if result.agent else agent_id,
        session_id=session_id,
        status=result.status,
        output=output,
        waiting_for=result.waiting_for,
        usage=usage,
    )


# ─── Routes ──────────────────────────────────────────────────────────────────


@router.post("/api/completions")
async def completions(
    body: ChatRequest,
    request: Request,
    response: Response,
    user_id: UserId = Depends(require_auth),
):
    runtime: RuntimeContext = request.app.state.runtime
    settings = request.app.state.settings
    templates: dict = request.app.state.templates
    rate_limiter = request.app.state.rate_limiter

    rate_limiter.check(str(user_id), response)

    # Resolve agent template
    template = templates.get(body.agent)
    if not template:
        raise HTTPException(status_code=404, detail=f"Agent not found: {body.agent}")

    # Create or reuse session
    if body.session_id:
        session = await runtime.repositories.sessions.get_by_id(body.session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session not found: {body.session_id}")
    else:
        session = await runtime.repositories.sessions.create(user_id)

    # Create agent
    agent = await runtime.repositories.agents.create(CreateAgentInput(
        session_id=session.id,
        task=template.system_prompt,
        config=template.config,
    ))

    # Store user message
    user_content = body.input if isinstance(body.input, str) else json.dumps(body.input)
    await runtime.repositories.items.create(agent.id, MessageInput(
        role="user",
        content=user_content,
    ))

    exec = create_execution_context(
        trace_id=TraceId(str(uuid.uuid4())),
        root_agent_id=agent.id,
    )
    exec.user_id = str(user_id)
    exec.agent_name = body.agent
    exec.user_input = user_content

    if body.stream:
        return _stream_response(agent.id, runtime, settings, exec)

    # Synchronous response
    try:
        result = await asyncio.wait_for(
            run_agent(
                agent.id, runtime,
                max_turns=settings.agent_max_turns,
                execution=exec,
            ),
            timeout=120,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Agent execution timed out")

    return _format_chat_response(agent.id, session.id, result)


def _stream_response(
    agent_id: AgentId,
    runtime: RuntimeContext,
    settings,
    exec: ExecutionContext,
) -> EventSourceResponse:
    async def event_generator():
        try:
            async for event in run_agent_stream(
                agent_id, runtime,
                max_turns=settings.agent_max_turns,
                execution=exec,
            ):
                yield {
                    "event": event["event"],
                    "data": json.dumps(event["data"]),
                }
        except Exception as e:
            yield {
                "event": "error",
                "data": json.dumps({"error": str(e)}),
            }

    return EventSourceResponse(event_generator())


@router.post("/api/agents/{agent_id}/deliver")
async def deliver(
    agent_id: str,
    body: DeliverRequest,
    request: Request,
    response: Response,
    user_id: UserId = Depends(require_auth),
):
    runtime: RuntimeContext = request.app.state.runtime
    rate_limiter = request.app.state.rate_limiter

    rate_limiter.check(str(user_id), response)

    result_obj = ToolOk(output=body.result) if not body.is_error else ToolErr(error=body.result)

    run_result = await deliver_result(
        AgentId(agent_id),
        body.call_id,
        result_obj,
        runtime,
    )

    if isinstance(run_result, RunResultErr):
        raise HTTPException(status_code=400, detail=run_result.error)

    # Load items for the response
    items = await runtime.repositories.items.list_by_agent(AgentId(agent_id))
    agent = await runtime.repositories.agents.get_by_id(AgentId(agent_id))
    session_id = agent.session_id if agent else SessionId("")

    return _format_chat_response(AgentId(agent_id), session_id, run_result, items)


@router.get("/api/agents/{agent_id}")
async def get_agent_status(
    agent_id: str,
    request: Request,
    user_id: UserId = Depends(require_auth),
):
    runtime: RuntimeContext = request.app.state.runtime

    agent = await runtime.repositories.agents.get_by_id(AgentId(agent_id))
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    items = await runtime.repositories.items.list_by_agent(AgentId(agent_id))
    output = [_item_to_output(item) for item in items]

    usage = None
    if agent.usage:
        u = agent.usage
        usage = UsageResponse(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            total_tokens=u.total_tokens,
            cached_tokens=u.cached_tokens,
        )

    return AgentStatusResponse(
        agent_id=agent.id,
        session_id=agent.session_id,
        status=agent.status,
        turn_count=agent.turn_count,
        waiting_for=list(agent.waiting_for),
        output=output,
        usage=usage,
        created_at=agent.created_at.isoformat(),
        started_at=agent.started_at.isoformat() if agent.started_at else None,
        completed_at=agent.completed_at.isoformat() if agent.completed_at else None,
    )
