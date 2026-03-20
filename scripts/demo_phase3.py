"""
Phase 3 demo — exercises SQLite persistence, MCP tools, and Langfuse tracing.

Starts the server in-process with DATABASE_URL pointing at a temporary SQLite
file, fires requests, then verifies that data survived in the database.

Usage:
    cd agent-skeletons/agent-full
    uv run python scripts/demo_phase3.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

# Add parent to path so we can import agent package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import aiosqlite
import httpx
import uvicorn
from httpx_sse import aconnect_sse

from loom.app import create_app
from loom.repositories.sqlite import SCHEMA_SQL

PORT = 3034
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "demo-token-123"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


# ─── helpers ─────────────────────────────────────────────────────────────────


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


async def wait_for_server(timeout: float = 15) -> None:
    async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as c:
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            try:
                r = await c.get(f"{BASE}/health")
                if r.status_code == 200:
                    return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                pass
            await asyncio.sleep(0.3)
    raise RuntimeError("Server did not start in time")


async def setup_temp_db(db_path: str) -> None:
    """Create schema in the temporary database."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    db = await aiosqlite.connect(db_path)
    try:
        await db.execute("PRAGMA journal_mode=WAL")
        await db.execute("PRAGMA foreign_keys=ON")
        await db.executescript(SCHEMA_SQL)
        await db.commit()
    finally:
        await db.close()


# ─── demos ───────────────────────────────────────────────────────────────────


async def demo_health_db() -> None:
    section("1. Health check (with SQLite)")
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{BASE}/health")
        data = r.json()
        print(f"GET /health -> {r.status_code}")
        print(f"  status: {data['status']}")
        print(f"  db:     {data['db']}")
        if not data["db"]:
            print("  WARNING: database not connected!")


async def demo_sync_persistent(agent: str = "alice") -> tuple[str, str]:
    """Run a sync completion and return (agent_id, session_id)."""
    section(f"2. Sync completion with persistence (agent={agent})")
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            f"{BASE}/api/completions",
            headers=HEADERS,
            json={
                "input": "What is 42 * 17 + 123? Use the calculator.",
                "agent": agent,
            },
        )
        print(f"POST /api/completions -> {r.status_code}")
        if r.status_code != 200:
            print(f"  error: {r.text[:300]}")
            return "", ""
        data = r.json()
        agent_id = data["agent_id"]
        session_id = data["session_id"]
        print(f"  agent_id:   {agent_id}")
        print(f"  session_id: {session_id}")
        print(f"  status:     {data['status']}")
        if data.get("usage"):
            u = data["usage"]
            print(f"  tokens:     {u['input_tokens']} in / {u['output_tokens']} out")
        print()
        for item in data.get("output", []):
            match item["type"]:
                case "message":
                    role = item.get("role", "?")
                    content = item.get("content", "")
                    text = content if isinstance(content, str) else str(content)
                    print(f"  [{role}] {text[:200]}")
                case "function_call":
                    print(f"  -> tool: {item['name']}({item['arguments']})")
                case "function_call_output":
                    print(f"  <- result: {item['output']}")
        return agent_id, session_id


async def demo_persistence_verify(agent_id: str) -> None:
    """Verify agent state survives by fetching it again."""
    section("3. Persistence verification (GET agent status)")
    async with httpx.AsyncClient() as c:
        r = await c.get(
            f"{BASE}/api/agents/{agent_id}",
            headers=HEADERS,
        )
        print(f"GET /api/agents/{agent_id} -> {r.status_code}")
        data = r.json()
        print(f"  status:     {data['status']}")
        print(f"  turns:      {data['turn_count']}")
        print(f"  items:      {len(data.get('output', []))}")
        if data.get("usage"):
            u = data["usage"]
            print(f"  tokens:     {u['total_tokens']} total")
        print(f"  created_at: {data.get('created_at', '?')}")
        print()
        print("  Persisted items:")
        for item in data.get("output", []):
            match item["type"]:
                case "message":
                    print(f"    [{item.get('role', '?')}] {str(item.get('content', ''))[:120]}")
                case "function_call":
                    print(f"    -> {item['name']}({item['arguments']})")
                case "function_call_output":
                    print(f"    <- {item['output']}")


async def demo_session_reuse(session_id: str) -> None:
    """Send a follow-up message in the same session."""
    section("4. Session reuse (same session_id, new agent)")
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            f"{BASE}/api/completions",
            headers=HEADERS,
            json={
                "input": "Now calculate 100 / 4. Use the calculator.",
                "agent": "alice",
                "session_id": session_id,
            },
        )
        print(f"POST /api/completions (session reuse) -> {r.status_code}")
        if r.status_code != 200:
            print(f"  error: {r.text[:300]}")
            return
        data = r.json()
        print(f"  agent_id:   {data['agent_id']}  (new agent, same session)")
        print(f"  session_id: {data['session_id']}")
        print(f"  status:     {data['status']}")
        for item in data.get("output", []):
            match item["type"]:
                case "message":
                    print(f"  [{item.get('role', '?')}] {str(item.get('content', ''))[:200]}")
                case "function_call":
                    print(f"  -> tool: {item['name']}({item['arguments']})")
                case "function_call_output":
                    print(f"  <- result: {item['output']}")


async def demo_direct_db_query(db_path: str) -> None:
    """Query the SQLite database directly to prove data is persisted."""
    section("5. Direct SQLite verification")
    db = await aiosqlite.connect(db_path)
    db.row_factory = aiosqlite.Row
    try:
        # Count rows in each table
        for table in ("sessions", "agents", "items"):
            cursor = await db.execute(f"SELECT COUNT(*) as cnt FROM {table}")
            row = await cursor.fetchone()
            print(f"  {table:>10}: {row['cnt']} rows")

        # Show agents with their status
        print()
        cursor = await db.execute(
            "SELECT id, status, turn_count, created_at FROM agents ORDER BY created_at"
        )
        rows = await cursor.fetchall()
        print(f"  Agents in DB ({len(rows)}):")
        for row in rows:
            print(f"    {row['id'][:12]}...  status={row['status']}  turns={row['turn_count']}")

    finally:
        await db.close()


async def demo_stream_persistent() -> None:
    """SSE streaming completion — data is persisted to SQLite too."""
    section("6. SSE streaming (with persistence)")
    async with httpx.AsyncClient(timeout=60) as c:
        async with aconnect_sse(
            c,
            "POST",
            f"{BASE}/api/completions",
            headers={**HEADERS, "Content-Type": "application/json"},
            json={
                "input": "Briefly explain what 2+2 is, in one sentence.",
                "agent": "bob",
                "stream": True,
            },
        ) as sse:
            agent_id = None
            async for event in sse.aiter_sse():
                data = json.loads(event.data) if event.data else {}
                match event.event:
                    case "agent.started":
                        agent_id = data.get("agent_id", "?")
                        print(f"  [started] agent={agent_id}")
                    case "text.delta":
                        print(data.get("delta", ""), end="", flush=True)
                    case "text.done":
                        print()
                    case "function_call.done":
                        print(f"\n  -> tool: {data.get('name')}({data.get('arguments')})")
                    case "agent.completed":
                        usage = data.get("usage")
                        if usage:
                            print(f"  [done] tokens: {usage.get('total_tokens', '?')}")
                        else:
                            print("  [done]")
                    case "error":
                        print(f"  [error] {data.get('error', '?')}")
                    case _:
                        pass

    # Verify streamed agent was persisted
    if agent_id and agent_id != "?":
        async with httpx.AsyncClient() as c:
            r = await c.get(f"{BASE}/api/agents/{agent_id}", headers=HEADERS)
            if r.status_code == 200:
                items = r.json().get("output", [])
                print(f"\n  Persisted after stream: {len(items)} items in DB")


async def demo_langfuse_status() -> None:
    """Check whether Langfuse tracing is active."""
    section("7. Langfuse tracing status")
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    sec = os.getenv("LANGFUSE_SECRET_KEY", "")
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    if pub and sec:
        print(f"  Langfuse is CONFIGURED")
        print(f"  host: {host}")
        print(f"  Traces from this demo should be visible in your Langfuse dashboard.")
    else:
        print("  Langfuse is NOT configured (no LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY)")
        print("  Set these env vars to enable tracing.")


async def demo_mcp_status() -> None:
    """Report MCP configuration status."""
    section("8. MCP tools status")
    mcp_dir = os.getenv("MCP_CONFIG_DIR", "")
    if mcp_dir:
        mcp_json = Path(mcp_dir) / ".mcp.json"
        if mcp_json.exists():
            config = json.loads(mcp_json.read_text())
            servers = config.get("mcpServers", {})
            print(f"  MCP config: {mcp_json}")
            print(f"  Servers:    {len(servers)}")
            for name, srv in servers.items():
                transport = srv.get("transport", "?")
                print(f"    - {name} ({transport})")
        else:
            print(f"  MCP_CONFIG_DIR={mcp_dir} but no .mcp.json found")
    else:
        print("  MCP is NOT configured (MCP_CONFIG_DIR not set)")
        print("  Set MCP_CONFIG_DIR and create .mcp.json to enable MCP tools.")


# ─── main ────────────────────────────────────────────────────────────────────


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY not set")
        sys.exit(1)

    # Create a temporary database for this demo
    tmp_dir = tempfile.mkdtemp(prefix="agent_phase3_")
    db_path = os.path.join(tmp_dir, "demo.db")
    print(f"Demo database: {db_path}")

    await setup_temp_db(db_path)
    print("Schema created.")

    # Configure server to use SQLite
    os.environ["PORT"] = str(PORT)
    os.environ["DATABASE_URL"] = db_path

    print("Starting agent server (with SQLite)...")
    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)

    server_task = asyncio.create_task(server.serve())

    try:
        await wait_for_server()
        print(f"Server ready at {BASE}")

        # 1. Health check — should show db: true
        await demo_health_db()

        # 2. Sync completion — persisted to SQLite
        agent_id, session_id = await demo_sync_persistent()

        if agent_id:
            # 3. Verify persistence via GET
            await demo_persistence_verify(agent_id)

            # 4. Reuse the same session
            await demo_session_reuse(session_id)

        # 5. Query DB directly
        await demo_direct_db_query(db_path)

        # 6. SSE streaming with persistence
        await demo_stream_persistent()

        # 7. Final DB state after all demos
        await demo_direct_db_query(db_path)

        # 8-9. Status of optional Phase 3 features
        await demo_langfuse_status()
        await demo_mcp_status()

        section("All Phase 3 demos complete!")
        print(f"  Database file: {db_path}")
        print(f"  You can inspect it with: sqlite3 {db_path}")

    finally:
        server.should_exit = True
        await server_task


if __name__ == "__main__":
    asyncio.run(main())
