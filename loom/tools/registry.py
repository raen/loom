"""Tool registry — manages available tools for agents."""

from __future__ import annotations

from typing import Any

from ..domain.agent import FunctionTool
from .protocol import Tool, ToolResult, ToolResultErr, ToolResultOk


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.definition.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[FunctionTool]:
        return [t.definition for t in self._tools.values()]

    async def execute(self, name: str, args: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if not tool:
            return ToolResultErr(error=f"Tool not found: {name}")
        try:
            return await tool.handler(args)
        except Exception as e:
            return ToolResultErr(error=str(e))


def create_tool_registry() -> ToolRegistry:
    return ToolRegistry()
