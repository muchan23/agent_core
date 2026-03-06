"""Tool abstraction and ToolResult."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentcore.state import AgentState


@dataclass
class ToolResult:
    """Result returned by a tool execution."""

    text_feedback: str
    """Feedback text sent back to the LLM."""

    images: list[str] = field(default_factory=list)
    """Image file paths for multimodal feedback."""

    terminate: bool = False
    """If True, the agent loop exits immediately."""

    output: Any = None
    """Structured output stored in AgentResult."""


class Tool(ABC):
    """Base class for all agent tools."""

    name: str
    """Tool name. Must match the name used in system prompt."""

    description: str = ""
    """Human-readable description of what this tool does. Used in build_system_prompt()."""

    parameters: dict = {}
    """JSON Schema object describing accepted parameters. Used in build_system_prompt().

    Example::

        parameters = {
            "query": {"type": "string", "description": "Search query text"},
        }
    """

    rules: list[str] = []
    """Per-tool important rules listed in the system prompt (like SAM3's 'Important rules' sections)."""

    is_terminal: bool = False
    """Whether this tool terminates the loop when called."""

    @abstractmethod
    def execute(self, state: AgentState, **params: Any) -> ToolResult:
        """Execute the tool with given parameters.

        Args:
            state: Current agent state.
            **params: Tool-specific parameters from LLM JSON.

        Returns:
            ToolResult with feedback and optional structured output.
        """
        ...
