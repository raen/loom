"""Tests for domain models and state transitions."""

from unittest.mock import MagicMock

import pytest

from loom.domain.agent import (
    AgentConfig,
    CreateAgentInput,
    add_usage,
    cancel_agent,
    complete_agent,
    create_agent,
    fail_agent,
    increment_turn,
    prepare_agent_for_next_turn,
    start_agent,
    wait_for_many,
    deliver_one,
)
from loom.domain.item import (
    FunctionCallItem,
    FunctionCallOutputItem,
    MessageItem,
    ReasoningItem,
    create_item,
    FunctionCallInput,
    FunctionCallOutputInput,
    MessageInput,
    ReasoningInput,
)
from loom.domain.session import create_session
from loom.domain.types import (
    AgentId,
    AgentStatus,
    CallId,
    ItemId,
    SessionId,
    TokenUsage,
    WaitType,
    WaitingFor,
)
from loom.domain.agent import Agent


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _make_agent(**overrides) -> Agent:
    defaults = {
        "id": AgentId("agent-1"),
        "session_id": SessionId("session-1"),
        "root_agent_id": AgentId("agent-1"),
        "task": "Test task",
        "config": AgentConfig(model="openai:gpt-4o"),
    }
    return Agent(**(defaults | overrides))


# ─── Agent creation ──────────────────────────────────────────────────────────


def test_create_agent():
    inp = CreateAgentInput(
        session_id=SessionId("s1"),
        task="Do something",
        config=AgentConfig(model="openai:gpt-4o"),
    )
    agent = create_agent(AgentId("a1"), inp)
    assert agent.id == AgentId("a1")
    assert agent.session_id == SessionId("s1")
    assert agent.root_agent_id == AgentId("a1")
    assert agent.status == AgentStatus.PENDING
    assert agent.turn_count == 0


def test_create_agent_with_parent():
    inp = CreateAgentInput(
        session_id=SessionId("s1"),
        root_agent_id=AgentId("root"),
        parent_id=AgentId("parent"),
        depth=2,
        task="Sub-task",
        config=AgentConfig(model="openai:gpt-4o"),
    )
    agent = create_agent(AgentId("child"), inp)
    assert agent.root_agent_id == AgentId("root")
    assert agent.parent_id == AgentId("parent")
    assert agent.depth == 2


# ─── State transitions ──────────────────────────────────────────────────────


def test_start_agent_from_pending():
    agent = _make_agent(status=AgentStatus.PENDING)
    result = start_agent(agent)
    assert result.ok
    assert result.agent.status == AgentStatus.RUNNING
    assert result.agent.started_at is not None


def test_start_agent_from_running_fails():
    agent = _make_agent(status=AgentStatus.RUNNING)
    result = start_agent(agent)
    assert not result.ok
    assert "Cannot start" in result.error


def test_complete_agent():
    agent = _make_agent(status=AgentStatus.RUNNING)
    result = complete_agent(agent, "done")
    assert result.ok
    assert result.agent.status == AgentStatus.COMPLETED
    assert result.agent.result == "done"
    assert result.agent.completed_at is not None


def test_complete_agent_from_pending_fails():
    agent = _make_agent(status=AgentStatus.PENDING)
    result = complete_agent(agent, "done")
    assert not result.ok


def test_fail_agent():
    agent = _make_agent(status=AgentStatus.RUNNING)
    failed = fail_agent(agent, "something broke")
    assert failed.status == AgentStatus.FAILED
    assert failed.error == "something broke"
    assert failed.completed_at is not None


def test_cancel_agent():
    agent = _make_agent(status=AgentStatus.RUNNING)
    cancelled = cancel_agent(agent)
    assert cancelled.status == AgentStatus.CANCELLED
    assert cancelled.completed_at is not None


def test_wait_for_many():
    agent = _make_agent(status=AgentStatus.RUNNING)
    waiting = [
        WaitingFor(call_id=CallId("c1"), type=WaitType.TOOL, name="tool1"),
        WaitingFor(call_id=CallId("c2"), type=WaitType.HUMAN, name="ask"),
    ]
    result = wait_for_many(agent, waiting)
    assert result.ok
    assert result.agent.status == AgentStatus.WAITING
    assert len(result.agent.waiting_for) == 2


def test_wait_from_pending_fails():
    agent = _make_agent(status=AgentStatus.PENDING)
    result = wait_for_many(agent, [])
    assert not result.ok


def test_deliver_one():
    agent = _make_agent(
        status=AgentStatus.WAITING,
        waiting_for=[
            WaitingFor(call_id=CallId("c1"), type=WaitType.TOOL, name="t1"),
            WaitingFor(call_id=CallId("c2"), type=WaitType.TOOL, name="t2"),
        ],
    )
    result = deliver_one(agent, CallId("c1"))
    assert result.ok
    assert result.agent.status == AgentStatus.WAITING  # still waiting for c2
    assert len(result.agent.waiting_for) == 1

    result2 = deliver_one(result.agent, CallId("c2"))
    assert result2.ok
    assert result2.agent.status == AgentStatus.RUNNING  # all delivered


def test_deliver_unknown_call_fails():
    agent = _make_agent(
        status=AgentStatus.WAITING,
        waiting_for=[WaitingFor(call_id=CallId("c1"), type=WaitType.TOOL, name="t1")],
    )
    result = deliver_one(agent, CallId("unknown"))
    assert not result.ok


def test_increment_turn():
    agent = _make_agent(turn_count=3)
    updated = increment_turn(agent)
    assert updated.turn_count == 4


def test_add_usage():
    agent = _make_agent()
    usage1 = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
    updated = add_usage(agent, usage1)
    assert updated.usage.input_tokens == 100

    usage2 = TokenUsage(input_tokens=200, output_tokens=100, total_tokens=300)
    updated2 = add_usage(updated, usage2)
    assert updated2.usage.input_tokens == 300
    assert updated2.usage.total_tokens == 450


def test_prepare_agent_for_next_turn():
    agent = _make_agent(status=AgentStatus.COMPLETED, result="done")
    result = prepare_agent_for_next_turn(agent)
    assert result.ok
    assert result.agent.status == AgentStatus.PENDING
    assert result.agent.result is None


def test_prepare_agent_running_fails():
    agent = _make_agent(status=AgentStatus.RUNNING)
    result = prepare_agent_for_next_turn(agent)
    assert not result.ok


# ─── Session ─────────────────────────────────────────────────────────────────


def test_create_session():
    session = create_session(SessionId("s1"), title="Test")
    assert session.id == SessionId("s1")
    assert session.title == "Test"
    assert session.status.value == "active"


# ─── Items ───────────────────────────────────────────────────────────────────


def test_create_message_item():
    item = create_item(
        ItemId("i1"), AgentId("a1"), 1,
        MessageInput(role="user", content="hello"),
    )
    assert isinstance(item, MessageItem)
    assert item.role == "user"
    assert item.content == "hello"


def test_create_function_call_item():
    item = create_item(
        ItemId("i2"), AgentId("a1"), 2,
        FunctionCallInput(call_id=CallId("c1"), name="calc", arguments={"a": 1}),
    )
    assert isinstance(item, FunctionCallItem)
    assert item.name == "calc"
    assert item.call_id == CallId("c1")


def test_create_function_call_output_item():
    item = create_item(
        ItemId("i3"), AgentId("a1"), 3,
        FunctionCallOutputInput(call_id=CallId("c1"), output="42"),
    )
    assert isinstance(item, FunctionCallOutputItem)
    assert item.output == "42"


def test_create_reasoning_item():
    item = create_item(
        ItemId("i4"), AgentId("a1"), 4,
        ReasoningInput(summary="thinking..."),
    )
    assert isinstance(item, ReasoningItem)
    assert item.summary == "thinking..."


def test_create_item_unknown_type_raises():
    fake = MagicMock()
    fake.type = "unknown"
    fake.turn_number = None
    fake.model_dump.return_value = {"type": "unknown", "turn_number": None}

    with pytest.raises(ValueError, match="Unknown item type"):
        create_item(ItemId("i5"), AgentId("a1"), 5, fake)


# ─── Immutability ────────────────────────────────────────────────────────────


def test_agent_is_frozen():
    agent = _make_agent()
    with pytest.raises(Exception):
        agent.status = AgentStatus.RUNNING  # type: ignore[misc]
