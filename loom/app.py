"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings
from .events.emitter import create_event_emitter
from .middleware.rate_limit import RateLimiter
from .providers.registry import ProviderRegistry
from .repositories.memory import create_memory_repositories
from .runtime.context import create_runtime_context
from .tools.calculator import calculator_tool
from .tools.registry import create_tool_registry
from .workspace.loader import load_workspace

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cleanup_fns: list = []

        # Provider registry
        providers = ProviderRegistry()

        if settings.openai_api_key:
            from .providers.openai_adapter import OpenAIConfig, create_openai_provider

            providers.register(create_openai_provider(
                OpenAIConfig(api_key=settings.openai_api_key),
            ))
            logger.info("Registered OpenAI provider")

        if settings.gemini_api_key:
            from .providers.gemini_adapter import GeminiConfig, create_gemini_provider

            providers.register(create_gemini_provider(
                GeminiConfig(api_key=settings.gemini_api_key),
            ))
            logger.info("Registered Gemini provider")

        # Repositories — SQLite if configured, else in-memory
        if settings.database_url:
            from .repositories.sqlite import create_sqlite_repositories

            repos = await create_sqlite_repositories(settings.database_url)
            cleanup_fns.append(repos.close)
            logger.info("Using SQLite repository: %s", settings.database_url)
        else:
            repos = create_memory_repositories()
            logger.info("Using in-memory repositories")

        # Tool registry
        tools = create_tool_registry()
        tools.register(calculator_tool)

        # Event emitter
        events = create_event_emitter()

        # Langfuse subscriber
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            from .events.langfuse_sub import subscribe_langfuse

            unsub_langfuse = subscribe_langfuse(
                events,
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            cleanup_fns.append(unsub_langfuse)
            logger.info("Langfuse tracing enabled")

        # MCP client
        mcp_manager = None
        if settings.mcp_config_dir:
            from .mcp.client import create_mcp_manager

            mcp_manager = await create_mcp_manager(settings.mcp_config_dir)
            cleanup_fns.append(mcp_manager.close)

            # Register MCP tools into the tool registry
            mcp_tools = await mcp_manager.list_tools()
            if mcp_tools:
                from .domain.agent import FunctionTool
                from .tools.protocol import Tool, ToolResultErr, ToolResultOk, ToolType

                for mcp_tool in mcp_tools:
                    async def _make_handler(mgr=mcp_manager, t=mcp_tool):
                        async def handler(args):
                            try:
                                result = await mgr.call_tool(t.prefixed_name, args)
                                return ToolResultOk(output=result)
                            except Exception as e:
                                return ToolResultErr(error=str(e))
                        return handler

                    tool = Tool(
                        type=ToolType.ASYNC,
                        definition=FunctionTool(
                            name=mcp_tool.prefixed_name,
                            description=mcp_tool.description or "",
                            parameters=mcp_tool.input_schema,
                        ),
                        handler=await _make_handler(),
                    )
                    tools.register(tool)

                logger.info("Registered %d MCP tools", len(mcp_tools))

        # Runtime context
        runtime = create_runtime_context(events, repos, tools, providers, mcp=mcp_manager)

        # Workspace templates
        available_tool_defs = {t.name: t for t in tools.list()}
        workspace_path = Path(__file__).parent.parent / "workspace"
        templates = load_workspace(workspace_path, available_tool_defs)

        # Rate limiter
        rate_limiter = RateLimiter()

        # Store on app state
        app.state.settings = settings
        app.state.runtime = runtime
        app.state.templates = templates
        app.state.rate_limiter = rate_limiter

        logger.info(
            "Agent server ready — %d templates: %s",
            len(templates), list(templates.keys()),
        )

        yield

        # Shutdown — run cleanup in reverse order
        logger.info("Agent server shutting down")
        for fn in reversed(cleanup_fns):
            try:
                result = fn()
                if result is not None and hasattr(result, "__await__"):
                    await result
            except Exception:
                logger.exception("Cleanup error")

    app = FastAPI(title="Loom", lifespan=lifespan)

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routes
    from .routes.chat import router as chat_router
    from .routes.health import router as health_router

    app.include_router(health_router)
    app.include_router(chat_router)

    return app
