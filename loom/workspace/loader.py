"""Agent template loader — reads .agent.md files from workspace."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import frontmatter

from ..domain.agent import AgentConfig, FunctionTool

logger = logging.getLogger(__name__)


@dataclass
class AgentTemplate:
    name: str
    system_prompt: str
    config: AgentConfig
    description: str | None = None


def _resolve_tools(
    tool_names: list[str] | None,
    available_tools: dict[str, FunctionTool],
) -> list[FunctionTool]:
    if not tool_names:
        return []
    result = []
    for name in tool_names:
        tool_def = available_tools.get(name)
        if tool_def:
            result.append(tool_def)
        else:
            logger.warning("Tool '%s' referenced in template but not registered", name)
    return result


def load_agent_template(
    path: Path,
    available_tools: dict[str, FunctionTool] | None = None,
) -> AgentTemplate:
    post = frontmatter.load(str(path))
    meta = post.metadata

    name = path.stem.replace(".agent", "")

    tool_defs = _resolve_tools(
        meta.get("tools"),
        available_tools or {},
    )

    config = AgentConfig(
        model=meta.get("model", "openai:gpt-4o"),
        temperature=meta.get("temperature"),
        max_tokens=meta.get("max_tokens"),
        tools=tool_defs if tool_defs else None,
    )

    return AgentTemplate(
        name=name,
        system_prompt=post.content.strip(),
        config=config,
        description=meta.get("description"),
    )


def load_workspace(
    workspace_dir: Path,
    available_tools: dict[str, FunctionTool] | None = None,
) -> dict[str, AgentTemplate]:
    agents_dir = workspace_dir / "agents"
    if not agents_dir.exists():
        logger.warning("Workspace agents directory not found: %s", agents_dir)
        return {}

    templates: dict[str, AgentTemplate] = {}
    for path in sorted(agents_dir.glob("*.agent.md")):
        try:
            template = load_agent_template(path, available_tools)
            templates[template.name] = template
            logger.info("Loaded agent template: %s", template.name)
        except Exception:
            logger.exception("Failed to load agent template: %s", path)

    return templates
