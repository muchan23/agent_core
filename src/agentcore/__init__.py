"""agentcore — Generic MLLM agent framework."""

from agentcore.agent_loop import AgentLoop, AgentMaxTurnsError, AgentResult, _SYSTEM_PROMPTS_DIR
from agentcore.context import ContextStrategy, KeepAllStrategy, SlidingWindowStrategy, ThreePartStrategy
from agentcore.llm_client import LLMClient, OpenAICompatibleClient
from agentcore.state import AgentState
from agentcore.tool import Tool, ToolResult

SYSTEM_PROMPTS_DIR = _SYSTEM_PROMPTS_DIR
"""Path to the built-in system_prompts/ directory.

Use this to reference bundled prompt files::

    from agentcore import SYSTEM_PROMPTS_DIR
    loop = AgentLoop(..., system_prompt=SYSTEM_PROMPTS_DIR / "default.txt")
"""

__all__ = [
    "AgentLoop",
    "AgentMaxTurnsError",
    "AgentResult",
    "AgentState",
    "ContextStrategy",
    "KeepAllStrategy",
    "LLMClient",
    "OpenAICompatibleClient",
    "SYSTEM_PROMPTS_DIR",
    "SlidingWindowStrategy",
    "ThreePartStrategy",
    "Tool",
    "ToolResult",
]
