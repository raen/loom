"""Tests for token estimation and context pruning."""

from loom.domain.item import FunctionCallOutputItem, MessageItem
from loom.domain.types import AgentId, CallId, ItemId, MessageRole
from loom.utils.pruning import (
    PruningThresholds,
    needs_pruning,
    prune_conversation,
    truncate_tool_output,
)
from loom.utils.tokens import (
    estimate_conversation_tokens,
    estimate_item_tokens,
    estimate_tokens,
)

# ─── Helpers ─────────────────────────────────────────────────────────────────

_seq = 0


def _msg(role: str, content: str) -> MessageItem:
    global _seq
    _seq += 1
    return MessageItem(
        id=ItemId(f"item-{_seq}"),
        agent_id=AgentId("a1"),
        sequence=_seq,
        role=MessageRole(role),
        content=content,
    )


def _tool_output(output: str) -> FunctionCallOutputItem:
    global _seq
    _seq += 1
    return FunctionCallOutputItem(
        id=ItemId(f"item-{_seq}"),
        agent_id=AgentId("a1"),
        sequence=_seq,
        call_id=CallId("c1"),
        output=output,
    )


# ─── Token estimation ───────────────────────────────────────────────────────


def test_estimate_tokens_basic():
    assert estimate_tokens("hello") == 2  # ceil(5/3.5)
    assert estimate_tokens("") == 0


def test_estimate_tokens_longer():
    # 100 chars → ceil(100/3.5) = 29
    assert estimate_tokens("x" * 100) == 29


def test_estimate_item_tokens():
    item = _msg("user", "hello world")
    tokens = estimate_item_tokens(item)
    assert tokens > 0


def test_estimate_conversation_tokens():
    items = [
        _msg("user", "hello"),
        _msg("assistant", "hi there"),
    ]
    tokens = estimate_conversation_tokens(items)
    assert tokens > 0


def test_estimate_conversation_with_system_prompt():
    items = [_msg("user", "hi")]
    with_system = estimate_conversation_tokens(items, "You are a helper.")
    without_system = estimate_conversation_tokens(items)
    assert with_system > without_system


# ─── Truncation ──────────────────────────────────────────────────────────────


def test_truncate_short_output():
    output = "short text"
    assert truncate_tool_output(output, 100) == output


def test_truncate_long_output():
    output = "x" * 200
    result = truncate_tool_output(output, 100)
    assert len(result) < 200
    assert "truncated" in result


def test_truncate_preserves_head_and_tail():
    output = "HEAD" + "x" * 200 + "TAIL"
    result = truncate_tool_output(output, 100)
    assert result.startswith("HEAD")
    assert result.endswith("TAIL")


# ─── Pruning ─────────────────────────────────────────────────────────────────


def test_needs_pruning_under_threshold():
    items = [_msg("user", "hi")]
    assert not needs_pruning(items, "system", 128_000, 0.85)


def test_needs_pruning_over_threshold():
    items = [_msg("user", "x" * 100_000)]
    assert needs_pruning(items, "system", 10_000, 0.85)


def test_prune_small_conversation_unchanged():
    items = [
        _msg("user", "hello"),
        _msg("assistant", "hi"),
    ]
    config = PruningThresholds()
    result = prune_conversation(items, "system", 128_000, config)
    assert result.dropped_count == 0
    assert len(result.items) == len(items)


def test_prune_drops_old_turns():
    items = []
    for i in range(20):
        items.append(_msg("user", f"question {i} " + "x" * 500))
        items.append(_msg("assistant", f"answer {i} " + "x" * 500))

    config = PruningThresholds(
        threshold=0.85,
        target_utilization=0.3,
        min_recent_turns=2,
        max_tool_output_chars=10_000,
    )
    result = prune_conversation(items, "system prompt", 5_000, config)
    assert result.dropped_count > 0
    assert len(result.items) < len(items)


def test_prune_truncates_large_tool_output():
    items = [
        _msg("user", "do something"),
        _tool_output("x" * 50_000),
    ]

    config = PruningThresholds(max_tool_output_chars=1_000)
    result = prune_conversation(items, None, 128_000, config)
    assert result.truncated_count == 1
