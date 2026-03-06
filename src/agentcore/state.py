"""Agent state definition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentcore.tool import ToolResult


@dataclass
class AgentState:
    """Mutable state shared across turns and tools."""

    turn: int = 0
    """Current turn number (0-indexed)."""

    messages: list[dict] = field(default_factory=list)
    """Full message history (OpenAI format)."""

    last_tool_call: dict | None = None
    """Parsed tool call from the most recent LLM response."""

    last_tool_result: ToolResult | None = None
    """Result of the most recently executed tool."""

    custom: dict[str, Any] = field(default_factory=dict)
    """Arbitrary per-tool shared data (e.g., used_prompts, latest_json_path)."""
