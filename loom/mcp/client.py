"""MCP client manager — connects to configured MCP servers, lists and calls tools."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from .types import McpConfig, McpHttpServer, McpStdioServer, McpToolInfo

logger = logging.getLogger(__name__)

SEPARATOR = "__"
CALL_TIMEOUT_S = 30


# ─── Content helpers ─────────────────────────────────────────────────────────

def _extract_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts = []
    for c in content:
        if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str):
            parts.append(c["text"])
        elif hasattr(c, "type") and c.type == "text" and hasattr(c, "text"):
            parts.append(c.text)
    return "\n".join(parts)


def _parse_prefixed_name(prefixed: str) -> tuple[str, str] | None:
    idx = prefixed.find(SEPARATOR)
    if idx == -1:
        return None
    return prefixed[:idx], prefixed[idx + len(SEPARATOR):]


def _map_tools(server_name: str, tools: list[Any]) -> list[McpToolInfo]:
    result = []
    for t in tools:
        name = t.name if hasattr(t, "name") else t.get("name", "")
        desc = t.description if hasattr(t, "description") else t.get("description")
        schema = t.inputSchema if hasattr(t, "inputSchema") else t.get("inputSchema", {})
        if isinstance(schema, str):
            schema = json.loads(schema)
        result.append(McpToolInfo(
            server=server_name,
            original_name=name,
            prefixed_name=f"{server_name}{SEPARATOR}{name}",
            description=desc,
            input_schema=schema if isinstance(schema, dict) else {},
        ))
    return result


# ─── Manager ─────────────────────────────────────────────────────────────────

class McpManager:
    """Manages MCP server connections, tool listing, and tool execution."""

    def __init__(self) -> None:
        self._sessions: dict[str, ClientSession] = {}
        self._cleanup_fns: list[Any] = []

    @property
    def server_names(self) -> list[str]:
        return list(self._sessions.keys())

    def server_status(self, name: str) -> str:
        return "connected" if name in self._sessions else "disconnected"

    async def connect(self, config: McpConfig, root_dir: str | Path = ".") -> None:
        root = Path(root_dir)
        for name, server_cfg in config.mcpServers.items():
            try:
                if isinstance(server_cfg, McpStdioServer) or server_cfg.transport == "stdio":
                    await self._connect_stdio(name, server_cfg, root)  # type: ignore[arg-type]
                elif isinstance(server_cfg, McpHttpServer) or server_cfg.transport == "http":
                    await self._connect_http(name, server_cfg)  # type: ignore[arg-type]
                else:
                    logger.warning("Unknown MCP transport for %s", name)
            except Exception:
                logger.exception("Failed to connect MCP server: %s", name)

    async def _connect_stdio(self, name: str, cfg: McpStdioServer, root: Path) -> None:
        params = StdioServerParameters(
            command=cfg.command,
            args=cfg.args,
            env=cfg.env or None,
            cwd=cfg.cwd or str(root),
        )
        # stdio_client is an async context manager that yields (read, write)
        read_stream, write_stream = await self._enter_cm(stdio_client(params))
        session = await self._enter_cm(ClientSession(read_stream, write_stream))
        await session.initialize()
        self._sessions[name] = session
        logger.info("MCP stdio server connected: %s", name)

    async def _connect_http(self, name: str, cfg: McpHttpServer) -> None:
        read_stream, write_stream, _ = await self._enter_cm(
            streamablehttp_client(cfg.url, headers=cfg.headers or None),
        )
        session = await self._enter_cm(ClientSession(read_stream, write_stream))
        await session.initialize()
        self._sessions[name] = session
        logger.info("MCP HTTP server connected: %s", name)

    async def _enter_cm(self, cm: Any) -> Any:
        """Enter an async context manager and track it for cleanup."""
        result = await cm.__aenter__()
        self._cleanup_fns.append(cm.__aexit__)
        return result

    async def list_tools(self) -> list[McpToolInfo]:
        all_tools: list[McpToolInfo] = []
        for name in self._sessions:
            all_tools.extend(await self.list_server_tools(name))
        return all_tools

    async def list_server_tools(self, server_name: str) -> list[McpToolInfo]:
        session = self._sessions.get(server_name)
        if not session:
            return []
        result = await session.list_tools()
        return _map_tools(server_name, result.tools)

    async def call_tool(
        self,
        prefixed_name: str,
        args: dict[str, Any],
    ) -> str:
        parsed = _parse_prefixed_name(prefixed_name)
        if not parsed:
            raise ValueError(f"Invalid MCP tool name: {prefixed_name}")

        server_name, tool_name = parsed
        session = self._sessions.get(server_name)
        if not session:
            raise ValueError(f"MCP server not connected: {server_name}")

        result = await asyncio.wait_for(
            session.call_tool(tool_name, arguments=args),
            timeout=CALL_TIMEOUT_S,
        )

        if result.isError:
            msg = _extract_text(result.content)
            raise RuntimeError(msg or "MCP tool returned an error")

        text = _extract_text(result.content)
        return text or json.dumps([c.model_dump() if hasattr(c, "model_dump") else str(c) for c in result.content])

    def parse_name(self, prefixed_name: str) -> tuple[str, str] | None:
        return _parse_prefixed_name(prefixed_name)

    async def close(self) -> None:
        for aexit in reversed(self._cleanup_fns):
            try:
                await aexit(None, None, None)
            except Exception:
                logger.exception("Error closing MCP resource")
        self._sessions.clear()
        self._cleanup_fns.clear()
        logger.info("All MCP connections closed")


async def load_mcp_config(root_dir: str | Path) -> McpConfig:
    """Load .mcp.json from root directory."""
    config_path = Path(root_dir) / ".mcp.json"
    if not config_path.exists():
        return McpConfig()
    try:
        raw = config_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        # Normalize server configs
        servers: dict[str, McpStdioServer | McpHttpServer] = {}
        for name, cfg in data.get("mcpServers", {}).items():
            if cfg.get("transport") == "http":
                servers[name] = McpHttpServer(**cfg)
            else:
                servers[name] = McpStdioServer(**cfg)
        return McpConfig(mcpServers=servers)
    except Exception as e:
        raise ValueError(f".mcp.json parse error: {e}") from e


async def create_mcp_manager(root_dir: str | Path = ".") -> McpManager:
    """Create and connect an MCP manager from .mcp.json config."""
    config = await load_mcp_config(root_dir)
    manager = McpManager()
    if config.mcpServers:
        await manager.connect(config, root_dir)
    return manager
