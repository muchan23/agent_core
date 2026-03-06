"""Tests for AgentLoop with a mock LLM client."""

import json
import pytest

from pathlib import Path

from agentcore import (
    AgentLoop,
    AgentMaxTurnsError,
    AgentResult,
    AgentState,
    KeepAllStrategy,
    LLMClient,
    SYSTEM_PROMPTS_DIR,
    SlidingWindowStrategy,
    ThreePartStrategy,
    Tool,
    ToolResult,
)


class MockLLMClient(LLMClient):
    """Returns pre-scripted responses in order."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = iter(responses)

    def generate(self, messages: list[dict]) -> str | None:
        return next(self._responses, None)


def _tool_call(name: str, **params) -> str:
    return f'<tool>{json.dumps({"name": name, "parameters": params})}</tool>'


# --- Fixtures ---

class EchoTool(Tool):
    name = "echo"

    def execute(self, state: AgentState, message: str = "") -> ToolResult:
        return ToolResult(text_feedback=f"Echo: {message}")


class AnswerTool(Tool):
    name = "answer"
    is_terminal = True

    def execute(self, state: AgentState, value: str = "") -> ToolResult:
        return ToolResult(text_feedback="Done", terminate=True, output=value)


SYSTEM_PROMPT = "Use <tool> to call tools."


# --- Tests ---

def test_single_turn_termination():
    """Agent terminates in one turn when terminal tool is called."""
    llm = MockLLMClient([_tool_call("answer", value="Paris")])
    loop = AgentLoop(llm, [EchoTool(), AnswerTool()], SYSTEM_PROMPT)
    result = loop.run("What is the capital of France?")

    assert isinstance(result, AgentResult)
    assert result.output == "Paris"
    assert result.turns_used == 1
    assert result.terminated_normally is True


def test_multi_turn_loop():
    """Agent loops through echo before answering."""
    llm = MockLLMClient([
        _tool_call("echo", message="searching..."),
        _tool_call("answer", value="Berlin"),
    ])
    loop = AgentLoop(llm, [EchoTool(), AnswerTool()], SYSTEM_PROMPT)
    result = loop.run("Capital of Germany?")

    assert result.output == "Berlin"
    assert result.turns_used == 2


def test_max_turns_raises():
    """AgentMaxTurnsError raised when loop exceeds max_turns."""
    # Always echo, never terminate
    llm = MockLLMClient([_tool_call("echo", message="x")] * 10)
    loop = AgentLoop(llm, [EchoTool()], SYSTEM_PROMPT, max_turns=3)

    with pytest.raises(AgentMaxTurnsError) as exc_info:
        loop.run("loop forever")
    assert exc_info.value.turns == 3


def test_unknown_tool_gives_feedback():
    """Unknown tool name produces error feedback without crashing."""
    llm = MockLLMClient([
        _tool_call("nonexistent"),
        _tool_call("answer", value="ok"),
    ])
    loop = AgentLoop(llm, [AnswerTool()], SYSTEM_PROMPT)
    result = loop.run("test")
    assert result.terminated_normally


def test_no_tool_call_in_response():
    """LLM response without <tool> block gets a correction feedback."""
    llm = MockLLMClient([
        "I think the answer is Paris.",
        _tool_call("answer", value="Paris"),
    ])
    loop = AgentLoop(llm, [AnswerTool()], SYSTEM_PROMPT)
    result = loop.run("Capital?")
    assert result.output == "Paris"
    assert result.turns_used == 2


def test_state_custom_dict():
    """Tools can read/write state.custom across turns."""
    class CounterTool(Tool):
        name = "counter"

        def execute(self, state: AgentState, **_) -> ToolResult:
            state.custom["count"] = state.custom.get("count", 0) + 1
            if state.custom["count"] >= 2:
                return ToolResult(text_feedback="done", terminate=True, output=state.custom["count"])
            return ToolResult(text_feedback="incremented")

    llm = MockLLMClient([_tool_call("counter")] * 5)
    loop = AgentLoop(llm, [CounterTool()], SYSTEM_PROMPT)
    result = loop.run("count to 2")
    assert result.output == 2


# --- Context strategy tests ---

def _make_messages(n: int) -> list[dict]:
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"})
    return msgs


def test_keep_all_strategy():
    msgs = _make_messages(5)
    state = AgentState(messages=msgs)
    result = KeepAllStrategy().prune(msgs, state)
    assert result == msgs


def test_sliding_window_strategy():
    msgs = _make_messages(10)
    state = AgentState(messages=msgs)
    result = SlidingWindowStrategy(window_size=3).prune(msgs, state)
    system = [m for m in msgs if m["role"] == "system"]
    assert result[:len(system)] == system
    assert len(result) == len(system) + 3


def test_three_part_strategy_keeps_initial():
    msgs = _make_messages(8)
    state = AgentState(messages=msgs)
    result = ThreePartStrategy(tail_turns=1).prune(msgs, state)
    # Should have: system + initial user + tail
    assert result[0]["role"] == "system"
    non_sys = [m for m in result if m["role"] != "system"]
    assert non_sys[0] == [m for m in msgs if m["role"] != "system"][0]


# --- build_system_prompt tests ---

class FullSearchTool(Tool):
    name = "search"
    description = "Search the web for information."
    parameters = {
        "query": {"type": "string", "description": "Search query", "required": True},
    }
    rules = ["Do not repeat the same query twice.", "Keep queries concise."]

    def execute(self, state, **_):
        return ToolResult(text_feedback="results")


class FullAnswerTool(Tool):
    name = "answer"
    description = "Return the final answer to the user."
    parameters = {"value": {"type": "string", "description": "Final answer text"}}
    is_terminal = True

    def execute(self, state, value=""):
        return ToolResult(text_feedback="done", terminate=True, output=value)


def test_build_system_prompt_contains_tool_names():
    prompt = AgentLoop.build_system_prompt([FullSearchTool(), FullAnswerTool()])
    assert "search" in prompt
    assert "answer" in prompt


def test_build_system_prompt_contains_format_instruction():
    prompt = AgentLoop.build_system_prompt([FullSearchTool()])
    assert "<tool>" in prompt
    assert "</tool>" in prompt


def test_build_system_prompt_contains_preamble():
    prompt = AgentLoop.build_system_prompt([FullSearchTool()], preamble="You are a researcher.")
    assert "You are a researcher." in prompt


def test_build_system_prompt_contains_parameters():
    prompt = AgentLoop.build_system_prompt([FullSearchTool()])
    assert "query" in prompt
    assert "Search query" in prompt


def test_build_system_prompt_contains_rules():
    prompt = AgentLoop.build_system_prompt([FullSearchTool()])
    assert "Do not repeat the same query twice." in prompt
    assert "Keep queries concise." in prompt


def test_build_system_prompt_terminal_note():
    prompt = AgentLoop.build_system_prompt([FullAnswerTool()])
    assert "ends the session" in prompt


def test_build_system_prompt_usable_as_system_prompt():
    """Prompt generated by build_system_prompt should work end-to-end."""
    prompt = AgentLoop.build_system_prompt(
        tools=[FullSearchTool(), FullAnswerTool()],
        preamble="You are a helpful assistant.",
    )
    llm = MockLLMClient([
        _tool_call("search", query="capital of France"),
        _tool_call("answer", value="Paris"),
    ])
    loop = AgentLoop(llm, [FullSearchTool(), FullAnswerTool()], system_prompt=prompt)
    result = loop.run("What is the capital of France?")
    assert result.output == "Paris"
    assert result.terminated_normally


# --- system_prompt file loading tests ---

def test_system_prompt_from_path(tmp_path):
    """AgentLoop loads system prompt from a Path object."""
    prompt_file = tmp_path / "my_prompt.txt"
    prompt_file.write_text("You are a test assistant.")
    llm = MockLLMClient([_tool_call("answer", value="ok")])
    loop = AgentLoop(llm, [AnswerTool()], system_prompt=prompt_file)
    assert loop._system_prompt == "You are a test assistant."


def test_system_prompt_default_file():
    """AgentLoop uses built-in default.txt when system_prompt is None."""
    llm = MockLLMClient([_tool_call("answer", value="ok")])
    loop = AgentLoop(llm, [AnswerTool()])
    assert len(loop._system_prompt) > 0
    assert "<tool>" in loop._system_prompt


def test_system_prompts_dir_exists():
    """SYSTEM_PROMPTS_DIR points to an existing directory with default.txt."""
    assert SYSTEM_PROMPTS_DIR.is_dir()
    assert (SYSTEM_PROMPTS_DIR / "default.txt").exists()


def test_system_prompt_from_system_prompts_dir():
    """Passing SYSTEM_PROMPTS_DIR / 'default.txt' explicitly works."""
    llm = MockLLMClient([_tool_call("answer", value="ok")])
    loop = AgentLoop(llm, [AnswerTool()], system_prompt=SYSTEM_PROMPTS_DIR / "default.txt")
    result = loop.run("test")
    assert result.terminated_normally
