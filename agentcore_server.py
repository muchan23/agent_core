"""
agentcore HTTP server — bridges the VS Code PM Navigator extension and the agentcore agent framework.
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from agentcore import AgentLoop, OpenAICompatibleClient, Tool, ToolResult, AgentState

# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

AGENTS_DIR = Path(__file__).parent / "src" / "agentcore" / "system_prompts" / "examples"

AGENT_TYPES = {
    "philosophy": "philosophy_discovery_agent.txt",
    "jtbd": "jtbd_agent.txt",
    "first_principles": "first_principles_agent.txt",
    "dialectics": "dialectics_agent.txt",
    "inversion": "inversion_agent.txt",
    "pragmatism": "pragmatism_agent.txt",
    "decision_support": "decision_support.txt",
    "diagnostic": "diagnostic_agent.txt",
    "yagni": "yagni_agent.txt",
}

AGENT_LABELS = {
    "philosophy": "哲学発見エージェント",
    "jtbd": "JTBDエージェント",
    "first_principles": "ファーストプリンシプルエージェント",
    "dialectics": "弁証法エージェント",
    "inversion": "逆算エージェント",
    "pragmatism": "プラグマティズムエージェント",
    "decision_support": "意思決定支援エージェント",
    "diagnostic": "診断エージェント",
    "yagni": "YAGNIエージェント",
}


# ---------------------------------------------------------------------------
# Interactive tool infrastructure
# ---------------------------------------------------------------------------

class InteractiveSession:
    """Manages one agent session running in a background thread."""

    def __init__(self) -> None:
        self._question_ready = threading.Event()
        self._answer_ready = threading.Event()
        self._current_question: str | None = None
        self._current_answer: str | None = None
        self._result: dict | None = None
        self._error: str | None = None
        self._done = False

    def wait_for_question(self, timeout: float = 60.0) -> str | None:
        """Called by HTTP handler: wait until agent asks a question or finishes."""
        self._question_ready.wait(timeout=timeout)
        self._question_ready.clear()
        return self._current_question

    def put_answer(self, answer: str) -> None:
        """Called by HTTP handler: deliver user's answer to the waiting tool."""
        self._current_answer = answer
        self._answer_ready.set()

    # ---- called from tool thread ----

    def ask(self, question: str) -> str:
        """Block agent loop: emit question, wait for user's answer."""
        self._current_question = question
        self._question_ready.set()
        self._answer_ready.wait()
        self._answer_ready.clear()
        return self._current_answer or ""

    def finish(self, result: dict) -> None:
        """Called when terminal tool fires."""
        self._result = result
        self._done = True
        self._current_question = None
        self._question_ready.set()


def make_tools(session: InteractiveSession, agent_type: str) -> list[Tool]:
    """Return the right set of tools for the given agent type."""

    if agent_type == "philosophy":

        class AskQuestion(Tool):
            name = "ask_question"

            def execute(self, state: AgentState, question: str = "", **_: Any) -> ToolResult:
                answer = session.ask(question)
                return ToolResult(text_feedback=answer)

        class SummarizePhilosophy(Tool):
            name = "summarize_philosophy"
            is_terminal = True

            def execute(
                self,
                state: AgentState,
                values: str = "",
                north_star: str = "",
                constraints: str = "",
                fears: str = "",
                **_: Any,
            ) -> ToolResult:
                result = {
                    "values": values,
                    "north_star": north_star,
                    "constraints": constraints,
                    "fears": fears,
                }
                session.finish(result)
                return ToolResult(
                    text_feedback="Philosophy summarized.",
                    terminate=True,
                    output=result,
                )

        return [AskQuestion(), SummarizePhilosophy()]

    elif agent_type == "jtbd":

        class AskClarification(Tool):
            name = "ask_clarification"

            def execute(self, state: AgentState, question: str = "", **_: Any) -> ToolResult:
                answer = session.ask(question)
                return ToolResult(text_feedback=answer)

        class GivePerspective(Tool):
            name = "give_perspective"
            is_terminal = True

            def execute(
                self,
                state: AgentState,
                perspective: str = "",
                key_insight: str = "",
                **_: Any,
            ) -> ToolResult:
                result = {"perspective": perspective, "key_insight": key_insight}
                session.finish(result)
                return ToolResult(text_feedback="Perspective delivered.", terminate=True, output=result)

        return [AskClarification(), GivePerspective()]

    else:
        # Generic: ask_question + answer
        class AskQuestionGeneric(Tool):
            name = "ask_question"

            def execute(self, state: AgentState, question: str = "", **_: Any) -> ToolResult:
                answer = session.ask(question)
                return ToolResult(text_feedback=answer)

        class AnswerGeneric(Tool):
            name = "answer"
            is_terminal = True

            def execute(self, state: AgentState, content: str = "", **_: Any) -> ToolResult:
                result = {"content": content}
                session.finish(result)
                return ToolResult(text_feedback="Done.", terminate=True, output=result)

        return [AskQuestionGeneric(), AnswerGeneric()]


# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------

sessions: dict[str, tuple[InteractiveSession, threading.Thread]] = {}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="agentcore server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartRequest(BaseModel):
    agent_type: str
    initial_message: str
    api_key: str
    document_context: str = ""


class ReplyRequest(BaseModel):
    session_id: str
    message: str


@app.get("/agents")
def list_agents():
    return [{"id": k, "label": v} for k, v in AGENT_LABELS.items()]


@app.post("/session/start")
def start_session(req: StartRequest):
    if req.agent_type not in AGENT_TYPES:
        raise HTTPException(400, f"Unknown agent type: {req.agent_type}")

    prompt_file = AGENTS_DIR / AGENT_TYPES[req.agent_type]
    if not prompt_file.exists():
        raise HTTPException(500, f"Prompt file not found: {prompt_file}")

    system_prompt = prompt_file.read_text()
    if req.document_context:
        system_prompt = system_prompt.replace(
            "{philosophy}", req.document_context
        )

    session = InteractiveSession()
    session_id = str(uuid.uuid4())

    llm = OpenAICompatibleClient(model="gpt-4o", api_key=req.api_key)
    tools = make_tools(session, req.agent_type)
    loop = AgentLoop(llm=llm, tools=tools, system_prompt=system_prompt, max_turns=20)

    def run():
        try:
            loop.run(req.initial_message)
        except Exception as e:
            session._error = str(e)
            session._done = True
            session._question_ready.set()

    thread = threading.Thread(target=run, daemon=True)
    sessions[session_id] = (session, thread)
    thread.start()

    question = session.wait_for_question()

    if session._done:
        del sessions[session_id]
        if session._error:
            raise HTTPException(500, session._error)
        return {"session_id": session_id, "done": True, "result": session._result}

    return {"session_id": session_id, "done": False, "question": question}


@app.post("/session/reply")
def reply_to_session(req: ReplyRequest):
    if req.session_id not in sessions:
        raise HTTPException(404, "Session not found")

    session, _ = sessions[req.session_id]
    session.put_answer(req.message)

    question = session.wait_for_question()

    if session._done:
        del sessions[req.session_id]
        if session._error:
            raise HTTPException(500, session._error)
        return {"done": True, "result": session._result}

    return {"done": False, "question": question}


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    sessions.pop(session_id, None)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7432)
