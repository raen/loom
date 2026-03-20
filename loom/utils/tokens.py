"""Token estimation — character-based heuristic.

~4 chars per token for English text is a reasonable approximation.
We use a conservative multiplier (3.5) so estimates run slightly high,
giving us a safety margin before hitting actual limits.
"""

from __future__ import annotations

import json
import math

from ..domain.item import Item

CHARS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _item_text_length(item: Item) -> int:
    match item.type:
        case "message":
            if isinstance(item.content, str):
                return len(item.content)
            return sum(
                len(p.text) for p in item.content if p.type == "text"
            )
        case "function_call":
            return len(item.name) + len(json.dumps(item.arguments))
        case "function_call_output":
            return len(item.output)
        case "reasoning":
            return len(item.summary or "")
        case _:
            return 0


def estimate_item_tokens(item: Item) -> int:
    return math.ceil(_item_text_length(item) / CHARS_PER_TOKEN)


def estimate_conversation_tokens(items: list[Item], system_prompt: str | None = None) -> int:
    chars = len(system_prompt) if system_prompt else 0
    for item in items:
        chars += _item_text_length(item)
        chars += 20  # overhead per item (role tags, separators, etc.)
    return math.ceil(chars / CHARS_PER_TOKEN)
