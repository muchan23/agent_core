"""Context management strategies for pruning message history."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentcore.state import AgentState


class ContextStrategy(ABC):
    """Base class for context pruning strategies."""

    @abstractmethod
    def prune(self, messages: list[dict], state: AgentState) -> list[dict]:
        """Return a pruned view of the message list.

        Args:
            messages: Full message history.
            state: Current agent state.

        Returns:
            Pruned message list passed to the next LLM call.
        """
        ...


class KeepAllStrategy(ContextStrategy):
    """Keep all messages (default, no pruning)."""

    def prune(self, messages: list[dict], state: AgentState) -> list[dict]:
        return messages


class SlidingWindowStrategy(ContextStrategy):
    """Keep only the system prompt plus the most recent N messages.

    Args:
        window_size: Number of recent non-system messages to retain.
    """

    def __init__(self, window_size: int) -> None:
        self.window_size = window_size

    def prune(self, messages: list[dict], state: AgentState) -> list[dict]:
        system = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]
        return system + non_system[-self.window_size :]


class ThreePartStrategy(ContextStrategy):
    """SAM3-style three-part context: system + initial user + recent tool exchange.

    Retains:
    - The system prompt (index 0)
    - The initial user message (index 1)
    - Everything from the most recent assistant message onward

    Args:
        tail_turns: Number of recent assistant/user pairs to keep (default 1).
    """

    def __init__(self, tail_turns: int = 1) -> None:
        self.tail_turns = tail_turns

    def prune(self, messages: list[dict], state: AgentState) -> list[dict]:
        if len(messages) <= 3:  # noqa: PLR2004
            return messages

        system = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        if not non_system:
            return system

        # Keep initial user message
        initial = non_system[:1]

        # Find assistant messages from the end and keep tail_turns pairs
        tail_count = self.tail_turns * 2  # assistant + user per turn
        tail = non_system[-tail_count:] if len(non_system) > 1 + tail_count else non_system[1:]

        return system + initial + tail
