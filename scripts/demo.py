"""
Loom CLI demo — multi-turn agent with calculator tool.

Usage:
    uv run python scripts/demo.py
"""

import asyncio
import os
import re
import sys
from pathlib import Path

# Add parent to path so we can import agent-cli package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

# Load .env from exercises/.env
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

from loom.config import Settings
from loom.domain.agent import AgentConfig, CreateAgentInput
from loom.domain.item import MessageInput
from loom.domain.types import AgentId, SessionId, TraceId
from loom.events.emitter import create_event_emitter
from loom.providers.openai_adapter import OpenAIConfig, create_openai_provider
from loom.providers.registry import ProviderRegistry
from loom.repositories.memory import create_memory_repositories
from loom.runtime.context import RuntimeContext, create_execution_context
from loom.runtime.runner import run_agent, RunResultOk, RunResultErr
from loom.tools.calculator import calculator_tool
from loom.tools.registry import create_tool_registry


SYSTEM_PROMPT = """\
You are a helpful assistant with access to a calculator tool.
When asked to perform math operations, use the calculator tool.
Always show your work and explain the result.
Format your responses as plain text suitable for a terminal.
Do NOT use LaTeX, markdown formatting, or special symbols like \\[ \\] \\( \\).
Use simple notation: * for multiply, / for divide, + for add, - for subtract.
"""


def _clean_for_terminal(text: str) -> str:
    """Strip LaTeX / markdown artifacts that clutter terminal output."""
    text = re.sub(r"\\\[|\\\]|\\\(|\\\)", "", text)
    text = text.replace("\\times", "*").replace("\\div", "/")
    text = text.replace("\\cdot", "*").replace("\\frac", "/")
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # **bold** -> bold
    text = re.sub(r"^#{1,3}\s+", "", text, flags=re.MULTILINE)  # ### heading -> heading
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse blank lines
    return text.strip()


async def main() -> None:
    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY not set in environment or .env file")
        sys.exit(1)

    model = os.getenv("DEFAULT_MODEL", "openai:gpt-4o-mini")

    # Register OpenAI provider
    providers = ProviderRegistry()
    providers.register(create_openai_provider(OpenAIConfig(api_key=api_key)))

    # Create runtime
    events = create_event_emitter()
    repos = create_memory_repositories()
    tools = create_tool_registry()
    tools.register(calculator_tool)

    runtime = RuntimeContext(events=events, repositories=repos, tools=tools, providers=providers)

    # Log events to console
    events.on_any(lambda e: print(f"  [{e.type}]"))

    # Create session and agent-cli
    session = await repos.sessions.create(title="Demo session")

    agent = await repos.agents.create(CreateAgentInput(
        session_id=session.id,
        task=SYSTEM_PROMPT,
        config=AgentConfig(
            model=model,
            tools=[calculator_tool.definition],
        ),
    ))

    # Add user message
    user_message = "What is 42 * 17 + 123? Also compute 999 / 3."
    print(f"\nUser: {user_message}\n")

    await repos.items.create(agent.id, MessageInput(
        role="user",
        content=user_message,
        turn_number=0,
    ))

    # Run agent-cli
    result = await run_agent(agent.id, runtime, max_turns=10)

    # Print result
    print()
    if isinstance(result, RunResultOk) and result.status == "completed":
        items = result.items or []
        for item in items:
            if item.type == "message" and item.role == "assistant":
                content = item.content if isinstance(item.content, str) else str(item.content)
                print(f"Assistant: {_clean_for_terminal(content)}")
            elif item.type == "function_call":
                print(f"  -> tool call: {item.name}({item.arguments})")
            elif item.type == "function_call_output":
                print(f"  <- tool result: {item.output}")

        if result.agent and result.agent.usage:
            u = result.agent.usage
            print(f"\nTokens: {u.input_tokens} in / {u.output_tokens} out / {u.total_tokens} total")
    elif isinstance(result, RunResultOk) and result.status == "waiting":
        print(f"Agent is waiting for: {result.waiting_for}")
    else:
        print(f"Agent failed: {result.error}")


if __name__ == "__main__":
    asyncio.run(main())
