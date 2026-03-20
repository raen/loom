"""Tool execution types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Awaitable, Callable

from ..domain.agent import FunctionTool


class ToolType(StrEnum):
    SYNC = "sync"
    ASYNC = "async"
    AGENT = "agent"
    HUMAN = "human"


@dataclass
class ToolResultOk:
    ok: bool = True
    output: str = ""


@dataclass
class ToolResultErr:
    ok: bool = False
    error: str = ""


ToolResult = ToolResultOk | ToolResultErr

ToolHandler = Callable[[dict[str, Any]], Awaitable[ToolResult]]


@dataclass
class Tool:
    type: ToolType
    definition: FunctionTool
    handler: ToolHandler
