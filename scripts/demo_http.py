"""
Phase 2 demo — exercises the HTTP API (sync + SSE streaming).

Starts the server in-process, then fires requests at it using httpx.

Usage:
    cd agent-skeletons/agent-full
    uv run python scripts/demo_http.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# Add parent to path so we can import agent package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import httpx
import uvicorn
from httpx_sse import aconnect_sse

from loom.app import create_app

PORT = 3033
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


# ─── demos ───────────────────────────────────────────────────────────────────


async def demo_health() -> None:
    section("1. Health check")
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{BASE}/health")
        print(f"GET /health -> {r.status_code}")
        print(json.dumps(r.json(), indent=2))


async def demo_sync(agent: str = "alice") -> str:
    section(f"2. Sync completion (agent={agent})")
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
            print(f"  error: {r.text[:200]}")
            return ""
        data = r.json()
        print(f"  agent_id:   {data['agent_id']}")
        print(f"  session_id: {data['session_id']}")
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
                    if isinstance(content, str):
                        print(f"  [{role}] {content[:200]}")
                    else:
                        print(f"  [{role}] {str(content)[:200]}")
                case "function_call":
                    print(f"  -> tool: {item['name']}({item['arguments']})")
                case "function_call_output":
                    print(f"  <- result: {item['output']}")
        return data["agent_id"]


async def demo_agent_status(agent_id: str) -> None:
    section("3. Agent status")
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


async def demo_stream() -> None:
    section("4. SSE streaming completion")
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
            full_text = ""
            async for event in sse.aiter_sse():
                data = json.loads(event.data) if event.data else {}
                match event.event:
                    case "agent.started":
                        print(f"  [started] agent={data.get('agent_id', '?')}")
                    case "text.delta":
                        delta = data.get("delta", "")
                        full_text += delta
                        print(delta, end="", flush=True)
                    case "text.done":
                        print()  # newline after streamed text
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
                        pass  # skip intermediate events


async def demo_no_auth() -> None:
    section("5. Auth check (no token)")
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{BASE}/api/completions",
            json={"input": "hello"},
        )
        print(f"POST /api/completions (no auth) -> {r.status_code}")
        print(f"  detail: {r.json().get('detail', r.text[:100])}")


# ─── main ────────────────────────────────────────────────────────────────────


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY not set")
        sys.exit(1)

    # Patch settings to use our port
    os.environ["PORT"] = str(PORT)

    print("Starting agent server...")
    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)

    # Run server in background
    server_task = asyncio.create_task(server.serve())

    try:
        await wait_for_server()
        print(f"Server ready at {BASE}")

        await demo_health()
        agent_id = await demo_sync()
        await demo_agent_status(agent_id)
        await demo_stream()
        await demo_no_auth()

        section("All demos complete!")

    finally:
        server.should_exit = True
        await server_task


if __name__ == "__main__":
    asyncio.run(main())
