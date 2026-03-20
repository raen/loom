"""Item — polymorphic conversation entries per agent."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field, Tag

from .types import AgentId, CallId, Content, ItemId, MessageRole


class _BaseItem(BaseModel):
    id: ItemId
    agent_id: AgentId
    sequence: int
    turn_number: int | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MessageItem(_BaseItem):
    type: Literal["message"] = "message"
    role: MessageRole
    content: Content


class FunctionCallItem(_BaseItem):
    type: Literal["function_call"] = "function_call"
    call_id: CallId
    name: str
    arguments: dict[str, Any]


class FunctionCallOutputItem(_BaseItem):
    type: Literal["function_call_output"] = "function_call_output"
    call_id: CallId
    output: str
    is_error: bool = False


class ReasoningItem(_BaseItem):
    type: Literal["reasoning"] = "reasoning"
    summary: str | None = None
    signature: str | None = None


Item = Annotated[
    Annotated[MessageItem, Tag("message")]
    | Annotated[FunctionCallItem, Tag("function_call")]
    | Annotated[FunctionCallOutputItem, Tag("function_call_output")]
    | Annotated[ReasoningItem, Tag("reasoning")],
    Discriminator("type"),
]


# Input types for creating items (without base fields)
class MessageInput(BaseModel):
    type: Literal["message"] = "message"
    role: MessageRole
    content: Content
    turn_number: int | None = None


class FunctionCallInput(BaseModel):
    type: Literal["function_call"] = "function_call"
    call_id: CallId
    name: str
    arguments: dict[str, Any]
    turn_number: int | None = None


class FunctionCallOutputInput(BaseModel):
    type: Literal["function_call_output"] = "function_call_output"
    call_id: CallId
    output: str
    is_error: bool = False
    turn_number: int | None = None


class ReasoningInput(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    summary: str | None = None
    signature: str | None = None
    turn_number: int | None = None


ItemInput = MessageInput | FunctionCallInput | FunctionCallOutputInput | ReasoningInput


def create_item(
    id: ItemId,
    agent_id: AgentId,
    sequence: int,
    inp: ItemInput,
) -> Item:
    base = {"id": id, "agent_id": agent_id, "sequence": sequence}
    data = {**base, **inp.model_dump()}
    match inp.type:
        case "message":
            return MessageItem(**data)
        case "function_call":
            return FunctionCallItem(**data)
        case "function_call_output":
            return FunctionCallOutputItem(**data)
        case "reasoning":
            return ReasoningItem(**data)
        case _:
            raise ValueError(f"Unknown item type: {inp.type}")


# Type guards
def is_message(item: Item) -> bool:
    return item.type == "message"


def is_function_call(item: Item) -> bool:
    return item.type == "function_call"


def is_function_call_output(item: Item) -> bool:
    return item.type == "function_call_output"


def is_reasoning(item: Item) -> bool:
    return item.type == "reasoning"
