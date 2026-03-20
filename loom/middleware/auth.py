"""Bearer token authentication."""

from __future__ import annotations

import hashlib

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..domain.types import UserId

_bearer = HTTPBearer()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:16]


async def require_auth(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> UserId:
    token = credentials.credentials
    if not token:
        raise HTTPException(status_code=401, detail="Missing bearer token")
    return UserId(_hash_token(token))
