# agent-core

Generic MLLM agent framework: LLM → tool call → feedback → loop.

Extracted from SAM3 Agent, usable in any Python project.

## Install

```bash
pip install -e /path/to/agent-core
# or
uv add /path/to/agent-core
```

## Quick Start

```python
from agentcore import AgentLoop, OpenAICompatibleClient, Tool, ToolResult

class SearchTool(Tool):
    name = "search"
    def execute(self, state, query: str) -> ToolResult:
        return ToolResult(text_feedback=f"Results for: {query}")

class AnswerTool(Tool):
    name = "answer"
    is_terminal = True
    def execute(self, state, final_answer: str) -> ToolResult:
        return ToolResult(text_feedback="Done", terminate=True, output=final_answer)

loop = AgentLoop(
    llm_client=OpenAICompatibleClient(model="gpt-4o"),
    tools=[SearchTool(), AnswerTool()],
    system_prompt="Use <tool>{\"name\": \"...\", \"parameters\": {...}}</tool> to call tools.",
    max_turns=20,
)
result = loop.run("What is the capital of France?")
print(result.output)
```

## Tool Call Format

The LLM must respond with:

```xml
<tool>{"name": "tool_name", "parameters": {"key": "value"}}</tool>
```

## Context Strategies

| Strategy | Description |
|---|---|
| `KeepAllStrategy` | No pruning (default) |
| `SlidingWindowStrategy(n)` | System + last N messages |
| `ThreePartStrategy(tail_turns)` | System + initial user + recent turns (SAM3 style) |
