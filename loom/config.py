"""Settings and model registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_settings import BaseSettings

from .utils.pruning import PruningThresholds

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Server
    port: int = 3000
    host: str = "127.0.0.1"

    # CORS
    cors_origins: list[str] = ["*"]

    # Provider keys
    openai_api_key: str = ""
    openrouter_api_key: str = ""
    gemini_api_key: str = ""

    # Default model — "provider:model" format
    default_model: str = "openai:gpt-4o"

    # Agent
    agent_max_turns: int = 10

    # Database
    database_url: str = ""  # Path to SQLite file; empty = in-memory

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # MCP
    mcp_config_dir: str = ""  # Directory containing .mcp.json; empty = disabled

    # Logging
    log_level: str = "info"

    model_config = {"env_file": str(_PROJECT_ROOT / ".env"), "extra": "ignore"}


# ─── Model registry ─────────────────────────────────────────────────────────


@dataclass
class ModelDefinition:
    id: str
    provider: str
    context_window: int
    max_output_tokens: int
    pruning: PruningThresholds


DEFAULT_PRUNING = PruningThresholds()

MODELS: dict[str, ModelDefinition] = {
    "gpt-4o": ModelDefinition(
        id="gpt-4o",
        provider="openai",
        context_window=128_000,
        max_output_tokens=16_384,
        pruning=DEFAULT_PRUNING,
    ),
    "gpt-4o-mini": ModelDefinition(
        id="gpt-4o-mini",
        provider="openai",
        context_window=128_000,
        max_output_tokens=16_384,
        pruning=DEFAULT_PRUNING,
    ),
    "gemini-2.0-flash": ModelDefinition(
        id="gemini-2.0-flash",
        provider="gemini",
        context_window=1_048_576,
        max_output_tokens=8_192,
        pruning=DEFAULT_PRUNING,
    ),
    "gemini-1.5-pro": ModelDefinition(
        id="gemini-1.5-pro",
        provider="gemini",
        context_window=2_097_152,
        max_output_tokens=8_192,
        pruning=DEFAULT_PRUNING,
    ),
    "gemini-1.5-flash": ModelDefinition(
        id="gemini-1.5-flash",
        provider="gemini",
        context_window=1_048_576,
        max_output_tokens=8_192,
        pruning=DEFAULT_PRUNING,
    ),
}


def get_model_definition(model_id: str) -> ModelDefinition:
    return MODELS.get(model_id, ModelDefinition(
        id=model_id,
        provider="openai",
        context_window=128_000,
        max_output_tokens=16_000,
        pruning=DEFAULT_PRUNING,
    ))
