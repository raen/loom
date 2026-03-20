"""Tests for tool registry and calculator."""

import pytest

from loom.tools.calculator import calculator_tool
from loom.tools.protocol import ToolResultErr, ToolResultOk
from loom.tools.registry import create_tool_registry


# ─── Calculator ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_calculator_add():
    result = await calculator_tool.handler({"operation": "add", "a": 2, "b": 3})
    assert isinstance(result, ToolResultOk)
    assert result.output == "5"


@pytest.mark.asyncio
async def test_calculator_subtract():
    result = await calculator_tool.handler({"operation": "subtract", "a": 10, "b": 4})
    assert isinstance(result, ToolResultOk)
    assert result.output == "6"


@pytest.mark.asyncio
async def test_calculator_multiply():
    result = await calculator_tool.handler({"operation": "multiply", "a": 7, "b": 6})
    assert isinstance(result, ToolResultOk)
    assert result.output == "42"


@pytest.mark.asyncio
async def test_calculator_divide():
    result = await calculator_tool.handler({"operation": "divide", "a": 10, "b": 2})
    assert isinstance(result, ToolResultOk)
    assert result.output == "5.0"


@pytest.mark.asyncio
async def test_calculator_divide_by_zero():
    result = await calculator_tool.handler({"operation": "divide", "a": 1, "b": 0})
    assert isinstance(result, ToolResultErr)
    assert "zero" in result.error.lower()


@pytest.mark.asyncio
async def test_calculator_unknown_operation():
    result = await calculator_tool.handler({"operation": "modulo", "a": 1, "b": 1})
    assert isinstance(result, ToolResultErr)


# ─── Tool registry ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_registry_register_and_execute():
    reg = create_tool_registry()
    reg.register(calculator_tool)

    result = await reg.execute("calculator", {"operation": "add", "a": 1, "b": 2})
    assert isinstance(result, ToolResultOk)
    assert result.output == "3"


@pytest.mark.asyncio
async def test_registry_unknown_tool():
    reg = create_tool_registry()
    result = await reg.execute("nonexistent", {})
    assert isinstance(result, ToolResultErr)
    assert "not found" in result.error.lower()


def test_registry_list():
    reg = create_tool_registry()
    reg.register(calculator_tool)
    tools = reg.list()
    assert len(tools) == 1
    assert tools[0].name == "calculator"


def test_registry_get():
    reg = create_tool_registry()
    reg.register(calculator_tool)
    tool = reg.get("calculator")
    assert tool is not None
    assert tool.definition.name == "calculator"
    assert reg.get("unknown") is None
