"""Context pruning — truncate large outputs, drop old turns, keep recent.

Operates on domain Items in-memory. DB history stays intact (audit trail).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..domain.item import Item
from .tokens import estimate_conversation_tokens


@dataclass
class PruningThresholds:
    threshold: float = 0.85
    target_utilization: float = 0.5
    min_recent_turns: int = 3
    max_tool_output_chars: int = 10_000
    enable_summarization: bool = True


@dataclass
class PruningResult:
    items: list[Item]
    estimated_tokens: int
    dropped_count: int
    truncated_count: int
    dropped_items: list[Item] = field(default_factory=list)


# ─── Truncation ──────────────────────────────────────────────────────────────


def truncate_tool_output(output: str, max_chars: int) -> str:
    if len(output) <= max_chars:
        return output
    half = max_chars // 2
    dropped = len(output) - max_chars
    return f"{output[:half]}\n\n[... {dropped} characters truncated ...]\n\n{output[-half:]}"


def _truncate_large_outputs(
    items: list[Item], max_chars: int,
) -> tuple[list[Item], int]:
    truncated_count = 0
    result = []
    for item in items:
        if item.type == "function_call_output" and len(item.output) > max_chars:
            truncated_count += 1
            result.append(item.model_copy(update={
                "output": truncate_tool_output(item.output, max_chars),
            }))
        else:
            result.append(item)
    return result, truncated_count


# ─── Turn identification ────────────────────────────────────────────────────


@dataclass
class _Turn:
    start_index: int
    end_index: int
    items: list[Item]


def _identify_turns(items: list[Item]) -> list[_Turn]:
    turns: list[_Turn] = []
    current_start = 0

    for i, item in enumerate(items):
        if item.type == "message" and item.role == "user" and i > 0:
            turns.append(_Turn(
                start_index=current_start,
                end_index=i - 1,
                items=items[current_start:i],
            ))
            current_start = i

    if current_start < len(items):
        turns.append(_Turn(
            start_index=current_start,
            end_index=len(items) - 1,
            items=items[current_start:],
        ))

    return turns


# ─── Core pruning ───────────────────────────────────────────────────────────


def prune_conversation(
    items: list[Item],
    system_prompt: str | None,
    context_window: int,
    config: PruningThresholds,
) -> PruningResult:
    target_tokens = int(context_window * config.target_utilization)

    # Step 1: truncate large outputs
    truncated, truncated_count = _truncate_large_outputs(items, config.max_tool_output_chars)

    estimate = estimate_conversation_tokens(truncated, system_prompt)
    if estimate <= target_tokens:
        return PruningResult(
            items=truncated, estimated_tokens=estimate,
            dropped_count=0, truncated_count=truncated_count,
        )

    # Step 2: drop old turns
    turns = _identify_turns(truncated)

    if len(turns) <= config.min_recent_turns:
        return PruningResult(
            items=truncated, estimated_tokens=estimate,
            dropped_count=0, truncated_count=truncated_count,
        )

    keep_first = turns[0]
    keep_recent = turns[-config.min_recent_turns :]
    droppable = list(turns[1 : -config.min_recent_turns])

    dropped_items: list[Item] = []
    dropped_count = 0

    while droppable:
        dropped_turn = droppable.pop(0)
        dropped_items.extend(dropped_turn.items)
        dropped_count += len(dropped_turn.items)

        remaining_items = (
            keep_first.items
            + [item for t in droppable for item in t.items]
            + [item for t in keep_recent for item in t.items]
        )

        estimate = estimate_conversation_tokens(remaining_items, system_prompt)
        if estimate <= target_tokens:
            return PruningResult(
                items=remaining_items, estimated_tokens=estimate,
                dropped_count=dropped_count, truncated_count=truncated_count,
                dropped_items=dropped_items,
            )

    # Dropped everything droppable, still over
    final_items = keep_first.items + [item for t in keep_recent for item in t.items]
    estimate = estimate_conversation_tokens(final_items, system_prompt)

    return PruningResult(
        items=final_items, estimated_tokens=estimate,
        dropped_count=dropped_count, truncated_count=truncated_count,
        dropped_items=dropped_items,
    )


def needs_pruning(
    items: list[Item],
    system_prompt: str | None,
    context_window: int,
    threshold: float,
) -> bool:
    estimate = estimate_conversation_tokens(items, system_prompt)
    return estimate > context_window * threshold
