"""Calculator tool — simple math operations."""

from __future__ import annotations

from ..domain.agent import FunctionTool
from .protocol import Tool, ToolResultErr, ToolResultOk, ToolType


def _calculate(operation: str, a: float, b: float) -> float:
    match operation:
        case "add":
            return a + b
        case "subtract":
            return a - b
        case "multiply":
            return a * b
        case "divide":
            if b == 0:
                raise ValueError("Division by zero")
            return a / b
        case _:
            raise ValueError(f"Unknown operation: {operation}")


calculator_tool = Tool(
    type=ToolType.SYNC,
    definition=FunctionTool(
        name="calculator",
        description="Perform basic math operations: add, subtract, multiply, divide",
        parameters={
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The math operation to perform",
                },
                "a": {"type": "number", "description": "First operand"},
                "b": {"type": "number", "description": "Second operand"},
            },
            "required": ["operation", "a", "b"],
        },
    ),
    handler=lambda args: _calculator_handler(args),
)


async def _calculator_handler(args: dict) -> ToolResultOk | ToolResultErr:
    try:
        result = _calculate(args["operation"], args["a"], args["b"])
        return ToolResultOk(output=str(result))
    except Exception as e:
        return ToolResultErr(error=str(e))
