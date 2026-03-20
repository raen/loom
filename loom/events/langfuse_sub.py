"""Langfuse event subscriber — maps agent events to Langfuse observations.

Uses the direct Langfuse Python SDK v4. Root agents create a trace via
start_observation; child agents nest under the parent span. Generations
and tool spans are created as children of the agent span.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from .emitter import AgentEventEmitter
from .types import (
    AgentCancelledEvent,
    AgentCompletedEvent,
    AgentEvent,
    AgentFailedEvent,
    AgentStartedEvent,
    AgentWaitingEvent,
    GenerationCompletedEvent,
    ToolCompletedEvent,
    ToolFailedEvent,
)

logger = logging.getLogger(__name__)


def _is_langfuse_available() -> bool:
    try:
        import langfuse  # noqa: F401
        return True
    except ImportError:
        return False


def subscribe_langfuse(
    events: AgentEventEmitter,
    *,
    public_key: str | None = None,
    secret_key: str | None = None,
    host: str | None = None,
) -> Callable[[], None]:
    """Attach Langfuse subscriber to event emitter. Returns unsubscribe function."""

    if not _is_langfuse_available():
        logger.info("langfuse not installed — subscriber disabled")
        return lambda: None

    if not public_key or not secret_key:
        logger.info("langfuse keys not configured — subscriber disabled")
        return lambda: None

    from langfuse import Langfuse

    lf = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host or "https://cloud.langfuse.com",
    )

    # Agent span refs — needed for nesting and lifecycle
    _spans: dict[str, Any] = {}     # agent_id → observation (span)

    unsubs: list[Callable[[], None]] = []

    # ── Agent lifecycle ──────────────────────────────────────────────────

    def _on_agent_started(event: AgentEvent) -> None:
        assert isinstance(event, AgentStartedEvent)
        ctx = event.ctx

        if ctx.depth == 0:
            # Root agent → create a new trace + root span
            trace_ctx = {
                "trace_id": lf.create_trace_id(),
            }
            if ctx.session_id:
                trace_ctx["session_id"] = ctx.session_id
            if event.user_id:
                trace_ctx["user_id"] = event.user_id

            span = lf.start_observation(
                trace_context=trace_ctx,
                name=event.agent_name or "agent",
                as_type="span",
                input=event.user_input or event.task,
                metadata={
                    "agent_id": ctx.agent_id,
                    "model": event.model,
                    "depth": ctx.depth,
                },
            )
            _spans[ctx.agent_id] = span
        else:
            # Child agent → create a span under parent
            parent_span = None
            if ctx.parent_agent_id:
                parent_span = _spans.get(ctx.parent_agent_id)
            if not parent_span and ctx.root_agent_id:
                parent_span = _spans.get(ctx.root_agent_id)

            if parent_span:
                span = parent_span.start_observation(
                    name=event.agent_name or "agent",
                    as_type="span",
                    input=event.task,
                    metadata={
                        "agent_id": ctx.agent_id,
                        "model": event.model,
                        "depth": ctx.depth,
                    },
                )
                _spans[ctx.agent_id] = span

    def _end_agent_span(agent_id: str, output: str | None = None, level: str | None = None) -> None:
        span = _spans.pop(agent_id, None)
        if not span:
            return
        if output or level:
            kwargs: dict[str, Any] = {}
            if output:
                kwargs["output"] = output
            if level:
                kwargs["level"] = level
                kwargs["status_message"] = output
            span.update(**kwargs)
        span.end()

    def _on_agent_completed(event: AgentEvent) -> None:
        assert isinstance(event, AgentCompletedEvent)
        _end_agent_span(event.ctx.agent_id, output=event.result or "Completed")

    def _on_agent_failed(event: AgentEvent) -> None:
        assert isinstance(event, AgentFailedEvent)
        _end_agent_span(event.ctx.agent_id, output=event.error, level="ERROR")

    def _on_agent_cancelled(event: AgentEvent) -> None:
        assert isinstance(event, AgentCancelledEvent)
        _end_agent_span(event.ctx.agent_id, output="Cancelled")

    def _on_agent_waiting(event: AgentEvent) -> None:
        assert isinstance(event, AgentWaitingEvent)
        wait_names = ", ".join(w.name for w in event.waiting_for)
        _end_agent_span(event.ctx.agent_id, output=f"Waiting for: {wait_names}")

    # ── Generation (LLM call) ────────────────────────────────────────────

    def _on_generation_completed(event: AgentEvent) -> None:
        assert isinstance(event, GenerationCompletedEvent)
        parent = _spans.get(event.ctx.agent_id)
        if not parent:
            return

        usage_dict = None
        if event.usage:
            u = event.usage
            if hasattr(u, "input_tokens"):
                usage_dict = {
                    "input": u.input_tokens,
                    "output": u.output_tokens,
                    "total": u.total_tokens,
                }
            elif isinstance(u, dict):
                usage_dict = {
                    "input": u.get("input_tokens", 0),
                    "output": u.get("output_tokens", 0),
                    "total": u.get("total_tokens", 0),
                }

        gen = parent.start_observation(
            name=event.model,
            as_type="generation",
            model=event.model,
            input=event.input,
            usage_details=usage_dict,
        )
        gen.update(output=event.output)
        gen.end()

    # ── Tool execution ───────────────────────────────────────────────────

    def _on_tool_completed(event: AgentEvent) -> None:
        assert isinstance(event, ToolCompletedEvent)
        parent = _spans.get(event.ctx.agent_id)
        if not parent:
            return

        tool_span = parent.start_observation(
            name=f"tool:{event.name}",
            as_type="span",
            input=event.arguments,
        )
        tool_span.update(output=event.output)
        tool_span.end()

    def _on_tool_failed(event: AgentEvent) -> None:
        assert isinstance(event, ToolFailedEvent)
        parent = _spans.get(event.ctx.agent_id)
        if not parent:
            return

        tool_span = parent.start_observation(
            name=f"tool:{event.name}",
            as_type="span",
            input=event.arguments,
        )
        tool_span.update(output=event.error, level="ERROR", status_message=event.error)
        tool_span.end()

    # ── Register handlers ────────────────────────────────────────────────

    unsubs.append(events.on("agent.started", _on_agent_started))
    unsubs.append(events.on("agent.completed", _on_agent_completed))
    unsubs.append(events.on("agent.failed", _on_agent_failed))
    unsubs.append(events.on("agent.cancelled", _on_agent_cancelled))
    unsubs.append(events.on("agent.waiting", _on_agent_waiting))
    unsubs.append(events.on("generation.completed", _on_generation_completed))
    unsubs.append(events.on("tool.completed", _on_tool_completed))
    unsubs.append(events.on("tool.failed", _on_tool_failed))

    logger.info("Langfuse subscriber attached")

    def unsubscribe() -> None:
        for unsub in unsubs:
            unsub()
        _spans.clear()
        lf.flush()

    return unsubscribe
