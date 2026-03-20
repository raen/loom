"""SQLite repository implementation using aiosqlite."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from ..domain.agent import Agent, AgentConfig, CreateAgentInput, create_agent
from ..domain.item import (
    FunctionCallItem,
    FunctionCallOutputItem,
    Item,
    ItemInput,
    MessageItem,
    ReasoningItem,
)
from ..domain.session import Session, create_session
from ..domain.types import (
    AgentId,
    AgentStatus,
    CallId,
    ItemId,
    SessionId,
    SessionStatus,
    TokenUsage,
    UserId,
    WaitingFor,
)

# ─── Schema DDL ──────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    user_id         TEXT,
    root_agent_id   TEXT,
    title           TEXT,
    summary         TEXT,
    status          TEXT NOT NULL DEFAULT 'active',
    created_at      REAL NOT NULL,
    updated_at      REAL
);
CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);

CREATE TABLE IF NOT EXISTS agents (
    id              TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(id),
    root_agent_id   TEXT NOT NULL,
    parent_id       TEXT,
    source_call_id  TEXT,
    depth           INTEGER NOT NULL DEFAULT 0,
    task            TEXT NOT NULL,
    config          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',
    waiting_for     TEXT NOT NULL DEFAULT '[]',
    result          TEXT,
    error           TEXT,
    turn_count      INTEGER NOT NULL DEFAULT 0,
    usage           TEXT,
    trace_id        TEXT,
    created_at      REAL NOT NULL,
    started_at      REAL,
    completed_at    REAL
);
CREATE INDEX IF NOT EXISTS agents_session_idx ON agents(session_id);
CREATE INDEX IF NOT EXISTS agents_parent_idx ON agents(parent_id);
CREATE INDEX IF NOT EXISTS agents_status_idx ON agents(status);

CREATE TABLE IF NOT EXISTS items (
    id              TEXT PRIMARY KEY,
    agent_id        TEXT NOT NULL REFERENCES agents(id),
    sequence        INTEGER NOT NULL,
    type            TEXT NOT NULL,
    role            TEXT,
    content         TEXT,
    call_id         TEXT,
    name            TEXT,
    arguments       TEXT,
    output          TEXT,
    is_error        INTEGER,
    summary         TEXT,
    signature       TEXT,
    turn_number     INTEGER,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS items_agent_seq_idx ON items(agent_id, sequence);
CREATE INDEX IF NOT EXISTS items_call_id_idx ON items(call_id);
"""


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _ts(dt: datetime | None) -> float | None:
    if dt is None:
        return None
    return dt.timestamp()


def _serialize_result(result: Any) -> str | None:
    """Serialize agent.result which may contain Pydantic models."""
    if result is None:
        return None
    if isinstance(result, list):
        items = []
        for item in result:
            if hasattr(item, "model_dump"):
                items.append(item.model_dump())
            else:
                items.append(item)
        return json.dumps(items)
    if hasattr(result, "model_dump"):
        return json.dumps(result.model_dump())
    return json.dumps(result)


def _dt(ts: float | None) -> datetime | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc)


# ─── Row ↔ Domain mappers ───────────────────────────────────────────────────

def _row_to_session(row: aiosqlite.Row) -> Session:
    return Session(
        id=SessionId(row["id"]),
        user_id=UserId(row["user_id"]) if row["user_id"] else None,
        root_agent_id=AgentId(row["root_agent_id"]) if row["root_agent_id"] else None,
        title=row["title"],
        summary=row["summary"],
        status=SessionStatus(row["status"]),
        created_at=_dt(row["created_at"]),  # type: ignore[arg-type]
        updated_at=_dt(row["updated_at"]),
    )


def _row_to_agent(row: aiosqlite.Row) -> Agent:
    config_data = json.loads(row["config"])
    waiting_data = json.loads(row["waiting_for"])
    usage_data = json.loads(row["usage"]) if row["usage"] else None

    return Agent(
        id=AgentId(row["id"]),
        session_id=SessionId(row["session_id"]),
        trace_id=row["trace_id"],
        root_agent_id=AgentId(row["root_agent_id"]),
        parent_id=AgentId(row["parent_id"]) if row["parent_id"] else None,
        source_call_id=CallId(row["source_call_id"]) if row["source_call_id"] else None,
        depth=row["depth"],
        task=row["task"],
        config=AgentConfig(**config_data),
        status=AgentStatus(row["status"]),
        waiting_for=[WaitingFor(**w) for w in waiting_data],
        result=json.loads(row["result"]) if row["result"] else None,
        error=row["error"],
        turn_count=row["turn_count"],
        usage=TokenUsage(**usage_data) if usage_data else None,
        created_at=_dt(row["created_at"]),  # type: ignore[arg-type]
        started_at=_dt(row["started_at"]),
        completed_at=_dt(row["completed_at"]),
    )


def _row_to_item(row: aiosqlite.Row) -> Item:
    base = {
        "id": ItemId(row["id"]),
        "agent_id": AgentId(row["agent_id"]),
        "sequence": row["sequence"],
        "turn_number": row["turn_number"],
        "created_at": _dt(row["created_at"]),
    }

    item_type = row["type"]
    if item_type == "message":
        content = json.loads(row["content"]) if row["content"] else ""
        return MessageItem(**base, role=row["role"], content=content)
    elif item_type == "function_call":
        arguments = json.loads(row["arguments"]) if row["arguments"] else {}
        return FunctionCallItem(
            **base, call_id=CallId(row["call_id"]), name=row["name"], arguments=arguments,
        )
    elif item_type == "function_call_output":
        return FunctionCallOutputItem(
            **base,
            call_id=CallId(row["call_id"]),
            output=row["output"] or "",
            is_error=bool(row["is_error"]),
        )
    elif item_type == "reasoning":
        return ReasoningItem(**base, summary=row["summary"], signature=row["signature"])
    else:
        raise ValueError(f"Unknown item type: {item_type}")


# ─── Repository implementations ─────────────────────────────────────────────

class SqliteSessionRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db

    async def create(self, user_id: UserId | None = None, title: str | None = None) -> Session:
        session = create_session(SessionId(str(uuid.uuid4())), user_id, title)
        await self._db.execute(
            "INSERT INTO sessions (id, user_id, title, status, created_at) VALUES (?, ?, ?, ?, ?)",
            (session.id, str(user_id) if user_id else None, title, session.status.value, _ts(session.created_at)),
        )
        await self._db.commit()
        return session

    async def get_by_id(self, id: SessionId) -> Session | None:
        cursor = await self._db.execute("SELECT * FROM sessions WHERE id = ?", (id,))
        row = await cursor.fetchone()
        return _row_to_session(row) if row else None

    async def list_by_user(self, user_id: UserId) -> list[Session]:
        cursor = await self._db.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at", (str(user_id),),
        )
        return [_row_to_session(r) for r in await cursor.fetchall()]

    async def update(self, session: Session) -> Session:
        await self._db.execute(
            """UPDATE sessions SET root_agent_id = ?, title = ?, summary = ?,
               status = ?, updated_at = ? WHERE id = ?""",
            (
                str(session.root_agent_id) if session.root_agent_id else None,
                session.title,
                session.summary,
                session.status.value,
                _ts(datetime.now(timezone.utc)),
                session.id,
            ),
        )
        await self._db.commit()
        return session


class SqliteAgentRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db

    async def create(self, inp: CreateAgentInput) -> Agent:
        agent = create_agent(AgentId(str(uuid.uuid4())), inp)
        await self._db.execute(
            """INSERT INTO agents
               (id, session_id, root_agent_id, parent_id, source_call_id, depth,
                task, config, status, waiting_for, turn_count, usage, trace_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                agent.id,
                agent.session_id,
                agent.root_agent_id,
                agent.parent_id,
                agent.source_call_id,
                agent.depth,
                agent.task,
                agent.config.model_dump_json(),
                agent.status.value,
                json.dumps([w.model_dump() for w in agent.waiting_for]),
                agent.turn_count,
                agent.usage.model_dump_json() if agent.usage else None,
                agent.trace_id,
                _ts(agent.created_at),
            ),
        )
        await self._db.commit()
        return agent

    async def get_by_id(self, id: AgentId) -> Agent | None:
        cursor = await self._db.execute("SELECT * FROM agents WHERE id = ?", (id,))
        row = await cursor.fetchone()
        return _row_to_agent(row) if row else None

    async def update(self, agent: Agent) -> Agent:
        await self._db.execute(
            """UPDATE agents SET task = ?, config = ?, status = ?, waiting_for = ?,
               result = ?, error = ?, turn_count = ?, usage = ?, trace_id = ?,
               started_at = ?, completed_at = ?
               WHERE id = ?""",
            (
                agent.task,
                agent.config.model_dump_json(),
                agent.status.value,
                json.dumps([w.model_dump() for w in agent.waiting_for]),
                _serialize_result(agent.result),
                agent.error,
                agent.turn_count,
                agent.usage.model_dump_json() if agent.usage else None,
                agent.trace_id,
                _ts(agent.started_at),
                _ts(agent.completed_at),
                agent.id,
            ),
        )
        await self._db.commit()
        return agent

    async def list_by_session(self, session_id: SessionId) -> list[Agent]:
        cursor = await self._db.execute(
            "SELECT * FROM agents WHERE session_id = ? ORDER BY created_at", (session_id,),
        )
        return [_row_to_agent(r) for r in await cursor.fetchall()]

    async def list_by_parent(self, parent_id: AgentId) -> list[Agent]:
        cursor = await self._db.execute(
            "SELECT * FROM agents WHERE parent_id = ? ORDER BY created_at", (parent_id,),
        )
        return [_row_to_agent(r) for r in await cursor.fetchall()]

    async def find_waiting_for_call(self, call_id: CallId) -> Agent | None:
        cursor = await self._db.execute(
            """SELECT * FROM agents WHERE status = 'waiting'
               AND EXISTS (
                   SELECT 1 FROM json_each(waiting_for)
                   WHERE json_extract(value, '$.call_id') = ?
               )
               LIMIT 1""",
            (str(call_id),),
        )
        row = await cursor.fetchone()
        return _row_to_agent(row) if row else None


class SqliteItemRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db

    async def create(self, agent_id: AgentId, inp: ItemInput) -> Item:
        # Atomically get next sequence
        cursor = await self._db.execute(
            "SELECT COALESCE(MAX(sequence), 0) FROM items WHERE agent_id = ?", (agent_id,),
        )
        row = await cursor.fetchone()
        sequence = (row[0] if row else 0) + 1

        item_id = ItemId(str(uuid.uuid4()))
        now = datetime.now(timezone.utc)
        now_ts = _ts(now)

        base_cols = "id, agent_id, sequence, type, turn_number, created_at"
        base_vals = (item_id, agent_id, sequence, inp.type, inp.turn_number, now_ts)

        if inp.type == "message":
            if isinstance(inp.content, str):
                content_json = json.dumps(inp.content)
            else:
                content_json = json.dumps([
                    p.model_dump() if hasattr(p, "model_dump") else p
                    for p in inp.content
                ])
            await self._db.execute(
                f"INSERT INTO items ({base_cols}, role, content) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (*base_vals, inp.role.value, content_json),
            )
        elif inp.type == "function_call":
            await self._db.execute(
                f"INSERT INTO items ({base_cols}, call_id, name, arguments) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*base_vals, inp.call_id, inp.name, json.dumps(inp.arguments)),
            )
        elif inp.type == "function_call_output":
            await self._db.execute(
                f"INSERT INTO items ({base_cols}, call_id, output, is_error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*base_vals, inp.call_id, inp.output, int(inp.is_error)),
            )
        elif inp.type == "reasoning":
            await self._db.execute(
                f"INSERT INTO items ({base_cols}, summary, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (*base_vals, inp.summary, inp.signature),
            )
        else:
            raise ValueError(f"Unknown item type: {inp.type}")

        await self._db.commit()

        # Return the created item via the factory
        from ..domain.item import create_item
        return create_item(item_id, agent_id, sequence, inp)

    async def get_by_id(self, id: ItemId) -> Item | None:
        cursor = await self._db.execute("SELECT * FROM items WHERE id = ?", (id,))
        row = await cursor.fetchone()
        return _row_to_item(row) if row else None

    async def list_by_agent(self, agent_id: AgentId) -> list[Item]:
        cursor = await self._db.execute(
            "SELECT * FROM items WHERE agent_id = ? ORDER BY sequence", (agent_id,),
        )
        return [_row_to_item(r) for r in await cursor.fetchall()]

    async def get_output_by_call_id(self, call_id: CallId) -> Item | None:
        cursor = await self._db.execute(
            "SELECT * FROM items WHERE call_id = ? AND type = 'function_call_output' LIMIT 1",
            (str(call_id),),
        )
        row = await cursor.fetchone()
        return _row_to_item(row) if row else None


# ─── Factory ─────────────────────────────────────────────────────────────────

@dataclass
class SqliteRepositories:
    sessions: SqliteSessionRepository
    agents: SqliteAgentRepository
    items: SqliteItemRepository
    _db: aiosqlite.Connection

    async def ping(self) -> bool:
        try:
            await self._db.execute("SELECT 1")
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self._db.close()


async def create_sqlite_repositories(db_path: str | Path) -> SqliteRepositories:
    db = await aiosqlite.connect(str(db_path))
    db.row_factory = aiosqlite.Row

    # SQLite best-practice pragmas
    await db.execute("PRAGMA journal_mode=WAL")
    await db.execute("PRAGMA synchronous=NORMAL")
    await db.execute("PRAGMA foreign_keys=ON")
    await db.execute("PRAGMA busy_timeout=5000")

    # Create tables
    await db.executescript(SCHEMA_SQL)
    await db.commit()

    return SqliteRepositories(
        sessions=SqliteSessionRepository(db),
        agents=SqliteAgentRepository(db),
        items=SqliteItemRepository(db),
        _db=db,
    )
