"""Session — user-facing conversation container."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from .types import AgentId, SessionId, SessionStatus, UserId


class Session(BaseModel):
    id: SessionId
    user_id: UserId | None = None
    root_agent_id: AgentId | None = None
    title: str | None = None
    summary: str | None = None
    status: SessionStatus = SessionStatus.ACTIVE
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime | None = None


def create_session(
    id: SessionId,
    user_id: UserId | None = None,
    title: str | None = None,
) -> Session:
    return Session(id=id, user_id=user_id, title=title)
