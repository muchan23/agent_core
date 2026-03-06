"""Main agent loop."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentcore.context import ContextStrategy, KeepAllStrategy
from agentcore.llm_client import LLMClient, OpenAICompatibleClient
from agentcore.state import AgentState
from agentcore.tool import Tool, ToolResult

_SYSTEM_PROMPTS_DIR = Path(__file__).parent / "system_prompts"

logger = logging.getLogger(__name__)

_TOOL_PATTERN = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)


@dataclass
class AgentResult:
    """Result returned by a completed agent run."""

    output: Any
    """Structured output from the terminal tool (ToolResult.output)."""

    messages: list[dict]
    """Full message history at the end of the run."""

    turns_used: int
    """Number of turns executed."""

    terminated_normally: bool
    """True if terminated via ToolResult.terminate, False if max_turns hit."""


class AgentMaxTurnsError(Exception):
    """Raised when the agent exceeds max_turns without termination."""

    def __init__(self, turns: int) -> None:
        super().__init__(f"Agent exceeded maximum turns ({turns})")
        self.turns = turns


class AgentLoop:
    """Generic MLLM agent loop with pluggable tools and context strategies.

    Args:
        llm_client: LLM client to use for generation.
        tools: List of Tool instances available to the agent.
        system_prompt: System prompt text (str) or path to a .txt file (Path).
            If a Path is given, the file is read at construction time.
            Defaults to the built-in ``system_prompts/default.txt``.
        context_strategy: Strategy for pruning message history each turn.
        max_turns: Maximum number of turns before raising AgentMaxTurnsError.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        tools: list[Tool],
        system_prompt: str | Path | None = None,
        context_strategy: ContextStrategy | None = None,
        max_turns: int = 100,
    ) -> None:
        self._llm = llm_client
        self._tools: dict[str, Tool] = {t.name: t for t in tools}
        if system_prompt is None:
            self._system_prompt = (_SYSTEM_PROMPTS_DIR / "default.txt").read_text().strip()
        elif isinstance(system_prompt, Path):
            self._system_prompt = system_prompt.read_text().strip()
        else:
            self._system_prompt = system_prompt
        self._context_strategy: ContextStrategy = context_strategy or KeepAllStrategy()
        self._max_turns = max_turns

    @staticmethod
    def build_system_prompt(tools: list[Tool], preamble: str = "") -> str:
        """Generate a system prompt from a list of tools.

        The generated prompt includes:
        - The preamble (agent role / overall behavior)
        - Tool-calling format instruction
        - Per-tool sections: name, description, parameters (JSON Schema), rules

        Args:
            tools: List of Tool instances to document.
            preamble: Agent role and overall behavior description.
                      Defaults to a generic assistant description.

        Returns:
            Complete system prompt string ready to pass to AgentLoop.

        Example::

            class SearchTool(Tool):
                name = "search"
                description = "Search the web for information."
                parameters = {"query": {"type": "string", "description": "Search query"}}
                rules = ["Be concise in your query.", "Do not repeat the same query twice."]

            prompt = AgentLoop.build_system_prompt(
                tools=[SearchTool(), AnswerTool()],
                preamble="You are a research assistant.",
            )
        """
        lines: list[str] = []

        if preamble:
            lines.append(preamble)
            lines.append("")

        lines += [
            "You must call exactly one tool per turn using this format:",
            '<tool>{"name": "tool_name", "parameters": {"key": "value"}}</tool>',
            "Stop immediately after the closing </tool> tag. Do not add any text after </tool>.",
            "If a tool call does not produce the intended result, try again with a different approach.",
            "",
            "Available tools:",
            "",
        ]

        for tool in tools:
            lines.append(f"{tool.name}: {tool.description}")

            if tool.parameters:
                param_lines = []
                for pname, pschema in tool.parameters.items():
                    ptype = pschema.get("type", "any")
                    pdesc = pschema.get("description", "")
                    required = pschema.get("required", False)
                    req_str = " (required)" if required else ""
                    param_lines.append(f'  - "{pname}" ({ptype}{req_str}): {pdesc}')
                lines.append("Parameters:")
                lines.extend(param_lines)
            else:
                lines.append("Parameters: None")

            if tool.is_terminal:
                lines.append("Note: Calling this tool ends the session immediately.")

            if tool.rules:
                lines.append("Important rules:")
                for i, rule in enumerate(tool.rules, 1):
                    lines.append(f"{i}. {rule}")

            lines.append("")

        return "\n".join(lines).rstrip()

    def run(
        self,
        initial_message: str,
        initial_images: list[str] = [],
    ) -> AgentResult:
        """Run the agent loop until termination or max_turns.

        Args:
            initial_message: The initial user message text.
            initial_images: Optional image file paths attached to the initial message.

        Returns:
            AgentResult with output, messages, and termination info.

        Raises:
            AgentMaxTurnsError: If the agent exceeds max_turns.
        """
        state = AgentState()

        # Build initial messages
        system_msg = {"role": "system", "content": self._system_prompt}
        user_content: list[dict] = [{"type": "text", "text": initial_message}]
        if initial_images:
            user_content.extend(self._build_image_content(initial_images))
        initial_user_msg = {"role": "user", "content": user_content}

        state.messages = [system_msg, initial_user_msg]

        while True:
            state.turn += 1
            logger.debug("Turn %d", state.turn)

            # Prune context
            pruned = self._context_strategy.prune(state.messages, state)

            # Generate
            generated = self._llm.generate(pruned)
            if generated is None:
                logger.warning("LLM returned None at turn %d", state.turn)
                generated = ""

            logger.debug("LLM output: %.200s", generated)

            # Parse tool call
            tool_call = self._parse_tool_call(generated)
            state.last_tool_call = tool_call

            # Append assistant message
            state.messages.append({"role": "assistant", "content": generated})

            if tool_call is None:
                logger.warning("No tool call found in LLM output at turn %d", state.turn)
                feedback_msg = self._build_user_message(
                    "No tool call detected. Please respond with a <tool> block.", []
                )
                state.messages.append(feedback_msg)
            else:
                tool_name = tool_call.get("name", "")
                params = tool_call.get("parameters", {})
                tool = self._tools.get(tool_name)

                if tool is None:
                    feedback_text = (
                        f"Unknown tool '{tool_name}'. Available tools: {list(self._tools.keys())}"
                    )
                    result = ToolResult(text_feedback=feedback_text)
                else:
                    try:
                        result = tool.execute(state, **params)
                    except Exception:
                        logger.exception("Tool '%s' raised an exception", tool_name)
                        result = ToolResult(text_feedback=f"Tool '{tool_name}' failed with an exception.")

                state.last_tool_result = result

                feedback_msg = self._build_user_message(result.text_feedback, result.images)
                state.messages.append(feedback_msg)

                if result.terminate:
                    logger.debug("Terminated normally at turn %d", state.turn)
                    return AgentResult(
                        output=result.output,
                        messages=state.messages,
                        turns_used=state.turn,
                        terminated_normally=True,
                    )

            if state.turn >= self._max_turns:
                raise AgentMaxTurnsError(self._max_turns)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_tool_call(self, text: str) -> dict | None:
        """Extract and parse a <tool>JSON</tool> block from LLM output."""
        match = _TOOL_PATTERN.search(text)
        if not match:
            return None
        raw = match.group(1).strip().replace("}}}", "}}")  # LLMs occasionally emit extra }
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Failed to parse tool JSON: %s", raw)
            return None

    def _build_image_content(self, image_paths: list[str]) -> list[dict]:
        if isinstance(self._llm, OpenAICompatibleClient):
            return OpenAICompatibleClient.build_image_content(image_paths)
        # Fallback: plain text paths (non-vision clients)
        return [{"type": "text", "text": f"[image: {p}]"} for p in image_paths]

    def _build_user_message(self, text: str, images: list[str]) -> dict:
        content: list[dict] = [{"type": "text", "text": text}]
        if images:
            content.extend(self._build_image_content(images))
        return {"role": "user", "content": content}
