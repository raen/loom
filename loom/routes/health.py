"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
async def health(request: Request):
    repos = request.app.state.runtime.repositories
    db_ok = await repos.ping()
    return {"status": "ok" if db_ok else "degraded", "db": db_ok}
