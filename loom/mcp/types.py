"""MCP configuration and client types."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class McpStdioServer(BaseModel):
    transport: str = "stdio"
    command: str
    args: list[str] = []
    env: dict[str, str] = {}
    cwd: str | None = None


class McpHttpServer(BaseModel):
    transport: str = "http"
    url: str
    headers: dict[str, str] = {}


McpServerConfig = McpStdioServer | McpHttpServer


class McpConfig(BaseModel):
    mcpServers: dict[str, McpServerConfig] = {}


class McpToolInfo(BaseModel):
    """Resolved MCP tool with server prefix."""

    server: str
    original_name: str
    prefixed_name: str
    description: str | None = None
    input_schema: dict[str, Any] = {}
