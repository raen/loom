"""In-memory repository implementations."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from ..domain.agent import Agent, CreateAgentInput, create_agent
from ..domain.item import Item, ItemInput, create_item
from ..domain.session import Session, create_session
from ..domain.types import AgentId, CallId, ItemId, SessionId, UserId


class MemorySessionRepository:
    def __init__(self) -> None:
        self._store: dict[SessionId, Session] = {}

    async def create(self, user_id: UserId | None = None, title: str | None = None) -> Session:
        session = create_session(SessionId(str(uuid.uuid4())), user_id, title)
        self._store[session.id] = session
        return session

    async def get_by_id(self, id: SessionId) -> Session | None:
        return self._store.get(id)

    async def list_by_user(self, user_id: UserId) -> list[Session]:
        return sorted(
            [s for s in self._store.values() if s.user_id == user_id],
            key=lambda s: s.created_at,
        )

    async def update(self, session: Session) -> Session:
        self._store[session.id] = session
        return session


class MemoryAgentRepository:
    def __init__(self) -> None:
        self._store: dict[AgentId, Agent] = {}

    async def create(self, inp: CreateAgentInput) -> Agent:
        agent = create_agent(AgentId(str(uuid.uuid4())), inp)
        self._store[agent.id] = agent
        return agent

    async def get_by_id(self, id: AgentId) -> Agent | None:
        return self._store.get(id)

    async def update(self, agent: Agent) -> Agent:
        self._store[agent.id] = agent
        return agent

    async def list_by_session(self, session_id: SessionId) -> list[Agent]:
        return sorted(
            [a for a in self._store.values() if a.session_id == session_id],
            key=lambda a: a.created_at,
        )

    async def list_by_parent(self, parent_id: AgentId) -> list[Agent]:
        return sorted(
            [a for a in self._store.values() if a.parent_id == parent_id],
            key=lambda a: a.created_at,
        )

    async def find_waiting_for_call(self, call_id: CallId) -> Agent | None:
        for agent in self._store.values():
            if agent.status == "waiting" and any(w.call_id == call_id for w in agent.waiting_for):
                return agent
        return None


class MemoryItemRepository:
    def __init__(self) -> None:
        self._store: dict[ItemId, Item] = {}
        self._sequences: dict[AgentId, int] = {}

    def _next_seq(self, agent_id: AgentId) -> int:
        current = self._sequences.get(agent_id, 0)
        self._sequences[agent_id] = current + 1
        return current + 1

    async def create(self, agent_id: AgentId, inp: ItemInput) -> Item:
        item = create_item(
            ItemId(str(uuid.uuid4())),
            agent_id,
            self._next_seq(agent_id),
            inp,
        )
        self._store[item.id] = item
        return item

    async def get_by_id(self, id: ItemId) -> Item | None:
        return self._store.get(id)

    async def list_by_agent(self, agent_id: AgentId) -> list[Item]:
        return sorted(
            [i for i in self._store.values() if i.agent_id == agent_id],
            key=lambda i: i.sequence,
        )

    async def get_output_by_call_id(self, call_id: CallId) -> Item | None:
        for item in self._store.values():
            if item.type == "function_call_output" and item.call_id == call_id:
                return item
        return None


@dataclass
class MemoryRepositories:
    sessions: MemorySessionRepository = field(default_factory=MemorySessionRepository)
    agents: MemoryAgentRepository = field(default_factory=MemoryAgentRepository)
    items: MemoryItemRepository = field(default_factory=MemoryItemRepository)

    async def ping(self) -> bool:
        return True


def create_memory_repositories() -> MemoryRepositories:
    return MemoryRepositories()
