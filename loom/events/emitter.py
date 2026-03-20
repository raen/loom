"""Event emitter — callback registry (Python equivalent of Node EventEmitter)."""

from __future__ import annotations

import logging
from typing import Callable

from .types import AgentEvent

logger = logging.getLogger(__name__)

EventHandler = Callable[[AgentEvent], None]


class AgentEventEmitter:
    def __init__(self) -> None:
        self._handlers: dict[str, list[EventHandler]] = {}
        self._any_handlers: list[EventHandler] = []

    def emit(self, event: AgentEvent) -> None:
        for handler in self._handlers.get(event.type, []):
            _safe_call(handler, event)
        for handler in self._any_handlers:
            _safe_call(handler, event)

    def on(self, event_type: str, handler: EventHandler) -> Callable[[], None]:
        self._handlers.setdefault(event_type, []).append(handler)

        def unsubscribe() -> None:
            handlers = self._handlers.get(event_type, [])
            if handler in handlers:
                handlers.remove(handler)

        return unsubscribe

    def on_any(self, handler: EventHandler) -> Callable[[], None]:
        self._any_handlers.append(handler)

        def unsubscribe() -> None:
            if handler in self._any_handlers:
                self._any_handlers.remove(handler)

        return unsubscribe


def _safe_call(handler: EventHandler, event: AgentEvent) -> None:
    try:
        handler(event)
    except Exception:
        logger.exception("Event handler error for %s", event.type)


def create_event_emitter() -> AgentEventEmitter:
    return AgentEventEmitter()
