# Loom

A reusable skeleton for building agent systems in Python. Provides an LLM-agnostic runtime with tool execution, session management, context pruning, and an HTTP API with SSE streaming — ready to be extended for specific use cases.

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment
cp .env.example .env
# Edit .env — at minimum set OPENAI_API_KEY

# 3a. Run CLI demo (no server needed)
uv run python scripts/demo.py

# 3b. Run HTTP server
uv run loom-server
# → http://127.0.0.1:3000
```

## Architecture

```
loom/                           # Main package
│
├── domain/                     # Pure domain types + state machine (no I/O)
│   ├── types.py                #   IDs, enums, ContentPart, TokenUsage, WaitingFor
│   ├── agent.py                #   Agent model + pure state transitions
│   ├── session.py              #   Session model + factory
│   └── item.py                 #   Item union (message, function_call, output, reasoning)
│
├── providers/                  # LLM provider abstraction
│   ├── protocol.py             #   Provider Protocol, request/response/stream types
│   ├── registry.py             #   ProviderRegistry class — resolve "provider:model" strings
│   ├── openai_adapter.py       #   OpenAI Responses API adapter (generate + stream)
│   └── gemini_adapter.py       #   Google Gemini adapter
│
├── tools/                      # Tool system
│   ├── protocol.py             #   Tool, ToolResult, ToolHandler, ToolType (sync/async/human/agent)
│   ├── registry.py             #   ToolRegistry — register, get, list, execute
│   └── calculator.py           #   Example tool (add, subtract, multiply, divide)
│
├── repositories/               # Data persistence (swappable)
│   ├── protocol.py             #   Repository Protocols (Session, Agent, Item, Repositories)
│   ├── memory.py               #   In-memory dict-based implementation
│   └── sqlite.py               #   SQLite (aiosqlite) implementation
│
├── runtime/                    # Agent execution engine
│   ├── context.py              #   RuntimeContext (deps), ExecutionContext (per-request)
│   └── runner.py               #   Agent loop: run_agent(), run_agent_stream(), deliver_result()
│
├── events/                     # Observability event system
│   ├── types.py                #   Event types (agent.*, turn.*, tool.*, generation.*)
│   ├── emitter.py              #   Callback-based event emitter
│   └── langfuse_sub.py         #   Langfuse tracing subscriber
│
├── routes/                     # HTTP API
│   ├── chat.py                 #   POST /api/completions, POST /api/agents/:id/deliver, GET /api/agents/:id
│   ├── health.py               #   GET /health
│   └── schemas.py              #   Request/response Pydantic models
│
├── middleware/                  # HTTP middleware
│   ├── auth.py                 #   Bearer token authentication (SHA-256 hash → UserId)
│   └── rate_limit.py           #   Per-user sliding window rate limiter
│
├── mcp/                        # Model Context Protocol integration
│   ├── client.py               #   MCP client manager (connects to external tool servers)
│   └── types.py                #   MCP tool type definitions
│
├── workspace/                  # Agent template loader
│   └── loader.py               #   Reads .agent.md files with frontmatter config
│
├── utils/                      # Utilities
│   ├── tokens.py               #   Token estimation (char-based heuristic)
│   └── pruning.py              #   Context pruning (truncate outputs, drop old turns)
│
├── config.py                   #   Settings (pydantic-settings) + model registry
├── app.py                      #   FastAPI application factory
└── main.py                     #   Uvicorn entrypoint

workspace/agents/               # Agent templates (loaded at startup)
├── alice.agent.md              #   General-purpose assistant with calculator
└── bob.agent.md                #   Second agent template

scripts/
├── demo.py                     #   CLI demo — multi-turn agent with calculator
├── demo_http.py                #   HTTP client demo
├── demo_phase3.py              #   SQLite + Langfuse + MCP demo
└── setup_db.py                 #   Database setup utility

tests/
├── test_domain.py              #   Agent state machine, sessions, items
├── test_providers.py           #   ProviderRegistry, model string parsing
├── test_tools.py               #   Calculator tool, ToolRegistry
├── test_repositories.py        #   In-memory repository CRUD
├── test_pruning.py             #   Token estimation, truncation, pruning
└── test_rate_limit.py          #   Rate limiter, window cleanup
```

## Key Concepts

### Agent State Machine

```
pending ──start──► running ──complete──► completed
                     │  ▲
                     │  │ (all results delivered)
                wait │  │ deliver
                     ▼  │
                   waiting
                     │
              fail/cancel
                     ▼
               failed/cancelled
```

Pure functions in `domain/agent.py` — no side effects, return new immutable model via `model_copy()`.

### Agent Loop (`runtime/runner.py`)

```
run_agent(agent_id)
  │
  ├─ start agent (pending → running)
  │
  └─ while running and turn_count < max_turns:
       │
       ├─ prepare_turn_input()     # load items, prune context, map to provider format
       ├─ provider.generate()      # call LLM
       └─ handle_turn_response()   # store output, execute sync tools, defer async/human tools
            │
            ├─ no function calls  → complete agent
            ├─ all sync tools     → continue (next turn)
            └─ deferred tools     → wait (return to caller)
```

`run_agent_stream()` provides the same loop with SSE events emitted at each step.

### Provider Abstraction

Models are addressed as `"provider:model"` strings (e.g. `"openai:gpt-4o"`, `"gemini:gemini-2.0-flash"`). `ProviderRegistry` resolves to `(Provider, model_name)`. Adapters implement the `Provider` protocol, mapping between unified types and provider-specific APIs.

Currently supported: **OpenAI** (Responses API) and **Google Gemini**.

### Agent Templates (`workspace/agents/*.agent.md`)

Define agents as markdown files with frontmatter:

```yaml
---
model: openai:gpt-4o
description: General-purpose assistant
tools:
  - calculator
temperature: 0.7
---

You are Alice, a helpful AI assistant.
```

Templates are loaded at startup and referenced by name in API requests (`"agent": "alice"`).

### Context Pruning (`utils/pruning.py`)

When conversation exceeds `threshold × context_window` tokens:
1. Truncate large tool outputs (head + tail)
2. Drop oldest turns (keep first + last N)
3. Inject session summary if available

### Repository Layer

Swappable persistence via Protocol classes. Two implementations:
- **In-memory** — dict-based, no setup, default for development
- **SQLite** — file-backed via aiosqlite, set `DATABASE_URL` to enable

### Observability

Callback-based event emitter fires `agent.*`, `turn.*`, `tool.*`, and `generation.*` events. Optional Langfuse subscriber provides tracing when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.

## HTTP API

All endpoints require a `Bearer` token in the `Authorization` header. The token is hashed to derive a `UserId` — any non-empty token works.

| Method | Endpoint                          | Description                          |
|--------|-----------------------------------|--------------------------------------|
| POST   | `/api/completions`                | Send message, run agent, get result  |
| POST   | `/api/agents/{agent_id}/deliver`  | Deliver async tool result            |
| GET    | `/api/agents/{agent_id}`          | Get agent status + output            |
| GET    | `/health`                         | Health check (includes DB status)    |

### POST /api/completions

```json
{
  "input": "What is 42 * 17?",
  "agent": "alice",
  "session_id": null,
  "stream": false
}
```

Set `"stream": true` for SSE streaming.

## Configuration

All settings are loaded from environment variables (or `.env` file). See `.env.example` for the full list.

| Variable              | Default                       | Description                              |
|-----------------------|-------------------------------|------------------------------------------|
| `OPENAI_API_KEY`      | `""`                          | OpenAI API key                           |
| `GEMINI_API_KEY`      | `""`                          | Google Gemini API key                    |
| `DEFAULT_MODEL`       | `openai:gpt-4o`              | Default model in `provider:model` format |
| `DATABASE_URL`        | `""` (in-memory)              | SQLite file path                         |
| `LANGFUSE_PUBLIC_KEY` | `""`                          | Enables Langfuse tracing when set        |
| `MCP_CONFIG_DIR`      | `""`                          | Directory with `.mcp.json` for MCP tools |
| `PORT`                | `3000`                        | HTTP server port                         |
| `AGENT_MAX_TURNS`     | `10`                          | Max agent loop iterations                |

## Testing

```bash
uv sync --group dev
uv run pytest tests/ -v
```

80 tests covering domain logic, providers, tools, repositories, pruning, and rate limiting.

## Extending

**Add a new LLM provider:**
1. Create `loom/providers/your_adapter.py` implementing the `Provider` protocol
2. Register it in `loom/app.py` lifespan (or in your own `create_app`)

**Add a new tool:**
1. Create `loom/tools/your_tool.py` with a `Tool` instance
2. Register it via `tools.register(your_tool)` in lifespan

**Add a new agent template:**
1. Create `workspace/agents/your_agent.agent.md` with frontmatter config

**Switch persistence:**
- Set `DATABASE_URL=path/to/db.sqlite` for SQLite
- Or implement the repository protocols for your own backend
