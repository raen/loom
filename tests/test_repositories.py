"""Tests for in-memory repositories."""

import pytest

from loom.domain.agent import AgentConfig, CreateAgentInput
from loom.domain.item import FunctionCallOutputInput, MessageInput
from loom.domain.types import (
    AgentId,
    AgentStatus,
    CallId,
    SessionId,
    UserId,
    WaitType,
    WaitingFor,
)
from loom.repositories.memory import create_memory_repositories


@pytest.fixture
def repos():
    return create_memory_repositories()


# ─── Sessions ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_session_create(repos):
    session = await repos.sessions.create(user_id=UserId("u1"), title="Test")
    assert session.id
    assert session.title == "Test"
    assert session.user_id == UserId("u1")


@pytest.mark.asyncio
async def test_session_get_by_id(repos):
    session = await repos.sessions.create(title="Test")
    fetched = await repos.sessions.get_by_id(session.id)
    assert fetched is not None
    assert fetched.id == session.id


@pytest.mark.asyncio
async def test_session_get_missing(repos):
    result = await repos.sessions.get_by_id(SessionId("nonexistent"))
    assert result is None


@pytest.mark.asyncio
async def test_session_list_by_user(repos):
    await repos.sessions.create(user_id=UserId("u1"), title="A")
    await repos.sessions.create(user_id=UserId("u1"), title="B")
    await repos.sessions.create(user_id=UserId("u2"), title="C")

    sessions = await repos.sessions.list_by_user(UserId("u1"))
    assert len(sessions) == 2


@pytest.mark.asyncio
async def test_session_update(repos):
    session = await repos.sessions.create(title="Old")
    updated = session.model_copy(update={"title": "New"})
    result = await repos.sessions.update(updated)
    assert result.title == "New"

    fetched = await repos.sessions.get_by_id(session.id)
    assert fetched.title == "New"


# ─── Agents ──────────────────────────────────────────────────────────────────


def _agent_input(session_id: SessionId) -> CreateAgentInput:
    return CreateAgentInput(
        session_id=session_id,
        task="Test",
        config=AgentConfig(model="openai:gpt-4o"),
    )


@pytest.mark.asyncio
async def test_agent_create(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))
    assert agent.id
    assert agent.session_id == session.id
    assert agent.status == AgentStatus.PENDING


@pytest.mark.asyncio
async def test_agent_get_by_id(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))
    fetched = await repos.agents.get_by_id(agent.id)
    assert fetched is not None
    assert fetched.id == agent.id


@pytest.mark.asyncio
async def test_agent_get_missing(repos):
    result = await repos.agents.get_by_id(AgentId("nonexistent"))
    assert result is None


@pytest.mark.asyncio
async def test_agent_update(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))
    updated = agent.model_copy(update={"status": AgentStatus.RUNNING})
    result = await repos.agents.update(updated)
    assert result.status == AgentStatus.RUNNING


@pytest.mark.asyncio
async def test_agent_list_by_session(repos):
    session = await repos.sessions.create()
    await repos.agents.create(_agent_input(session.id))
    await repos.agents.create(_agent_input(session.id))

    agents = await repos.agents.list_by_session(session.id)
    assert len(agents) == 2


@pytest.mark.asyncio
async def test_agent_list_by_parent(repos):
    session = await repos.sessions.create()
    parent = await repos.agents.create(_agent_input(session.id))

    child_inp = CreateAgentInput(
        session_id=session.id,
        parent_id=parent.id,
        task="Child",
        config=AgentConfig(model="openai:gpt-4o"),
    )
    await repos.agents.create(child_inp)

    children = await repos.agents.list_by_parent(parent.id)
    assert len(children) == 1


@pytest.mark.asyncio
async def test_agent_find_waiting_for_call(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))
    waiting_agent = agent.model_copy(update={
        "status": AgentStatus.WAITING,
        "waiting_for": [WaitingFor(call_id=CallId("c1"), type=WaitType.TOOL, name="t1")],
    })
    await repos.agents.update(waiting_agent)

    found = await repos.agents.find_waiting_for_call(CallId("c1"))
    assert found is not None
    assert found.id == agent.id

    not_found = await repos.agents.find_waiting_for_call(CallId("c999"))
    assert not_found is None


# ─── Items ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_item_create_message(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))
    item = await repos.items.create(agent.id, MessageInput(role="user", content="hello"))
    assert item.type == "message"
    assert item.content == "hello"
    assert item.sequence == 1


@pytest.mark.asyncio
async def test_item_sequence_increments(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))

    item1 = await repos.items.create(agent.id, MessageInput(role="user", content="a"))
    item2 = await repos.items.create(agent.id, MessageInput(role="assistant", content="b"))
    assert item1.sequence == 1
    assert item2.sequence == 2


@pytest.mark.asyncio
async def test_item_list_by_agent(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))

    await repos.items.create(agent.id, MessageInput(role="user", content="q"))
    await repos.items.create(agent.id, MessageInput(role="assistant", content="a"))

    items = await repos.items.list_by_agent(agent.id)
    assert len(items) == 2
    assert items[0].sequence < items[1].sequence


@pytest.mark.asyncio
async def test_item_get_by_id(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))
    item = await repos.items.create(agent.id, MessageInput(role="user", content="hi"))

    fetched = await repos.items.get_by_id(item.id)
    assert fetched is not None
    assert fetched.id == item.id


@pytest.mark.asyncio
async def test_item_get_output_by_call_id(repos):
    session = await repos.sessions.create()
    agent = await repos.agents.create(_agent_input(session.id))

    await repos.items.create(agent.id, FunctionCallOutputInput(
        call_id=CallId("c1"), output="result", is_error=False,
    ))

    output = await repos.items.get_output_by_call_id(CallId("c1"))
    assert output is not None
    assert output.output == "result"


# ─── Repositories ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_repos_ping(repos):
    assert await repos.ping() is True
