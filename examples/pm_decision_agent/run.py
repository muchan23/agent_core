"""意思決定支援エージェント — 哲学発見 → 診断 → フレームワーク適用"""

import itertools
import logging
import os
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

logging.getLogger("agentcore").setLevel(logging.ERROR)

from agentcore import AgentLoop, AgentState, LLMClient, OpenAICompatibleClient, Tool, ToolResult

load_dotenv()

_HERE = Path(__file__).parent
_PROMPTS_DIR = _HERE.parent.parent / "src/agentcore/system_prompts/examples"

FRAMEWORK_PROMPTS = {
    "jtbd":             "jtbd_agent.txt",
    "first_principles": "first_principles_agent.txt",
    "yagni":            "yagni_agent.txt",
    "inversion":        "inversion_agent.txt",
    "dialectics":       "dialectics_agent.txt",
    "pragmatism":       "pragmatism_agent.txt",
}

FRAMEWORK_LABELS = {
    "jtbd":             "JTBD（Jobs to be Done）",
    "first_principles": "第一原理思考",
    "yagni":            "YAGNI",
    "inversion":        "インバージョン",
    "dialectics":       "弁証法",
    "pragmatism":       "プラグマティズム",
}


# ------------------------------------------------------------------
# スピナー
# ------------------------------------------------------------------

class _Spinner:
    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, message: str = "考え中") -> None:
        self._message = message
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join()
        sys.stdout.write(f"\r{' ' * (len(self._message) + 6)}\r")
        sys.stdout.flush()

    def _spin(self) -> None:
        for frame in itertools.cycle(self.FRAMES):
            if not self._running:
                break
            sys.stdout.write(f"\r{frame} {self._message}...")
            sys.stdout.flush()
            time.sleep(0.08)


class SpinnerLLMClient(LLMClient):
    def __init__(self, inner: LLMClient, message: str = "考え中") -> None:
        self._inner = inner
        self._message = message

    def generate(self, messages: list[dict]) -> str | None:
        spinner = _Spinner(self._message)
        spinner.start()
        try:
            return self._inner.generate(messages)
        finally:
            spinner.stop()


# ------------------------------------------------------------------
# フェーズ1: 哲学発見ツール
# ------------------------------------------------------------------

class AskQuestionTool(Tool):
    name = "ask_question"
    description = "PMに1つだけ質問して、暗黙の価値観を引き出す。"
    parameters = {
        "question": {"type": "string", "description": "短く直接的な質問。", "required": True},
    }

    def execute(self, state: AgentState, question: str) -> ToolResult:
        count = state.custom.get("question_count", 0)
        if count >= 4:
            return ToolResult(text_feedback="質問上限に達しました。今すぐ summarize_philosophy を呼ぶこと。")
        state.custom["question_count"] = count + 1
        print(f"\n  {question}")
        answer = input("  >>> ")
        return ToolResult(text_feedback=f"PMの回答: {answer}")


class SummarizePhilosophyTool(Tool):
    name = "summarize_philosophy"
    description = "PMの哲学を構造化してフェーズを終了する。"
    parameters = {
        "values":      {"type": "string", "description": "このPMが大事にしている価値観（カンマ区切り）", "required": True},
        "north_star":  {"type": "string", "description": "このPMにとっての成功の定義（1文）",           "required": True},
        "constraints": {"type": "string", "description": "犠牲にできないもの（カンマ区切り）",           "required": True},
        "fears":       {"type": "string", "description": "最も恐れている失敗（カンマ区切り）",           "required": True},
    }
    is_terminal = True

    def execute(self, state: AgentState, values: str, north_star: str, constraints: str, fears: str) -> ToolResult:
        philosophy = {
            "values":      values,
            "north_star":  north_star,
            "constraints": constraints,
            "fears":       fears,
        }
        return ToolResult(
            text_feedback="哲学を記録しました。",
            terminate=True,
            output=philosophy,
        )


# ------------------------------------------------------------------
# フェーズ2: 診断ツール
# ------------------------------------------------------------------

class SelectFrameworksTool(Tool):
    name = "select_frameworks"
    description = "最適なフレームワークを選択して診断フェーズを終了する。"
    parameters = {
        "primary":   {"type": "string", "description": "主要フレームワーク名",   "required": True},
        "secondary": {"type": "string", "description": "補助フレームワーク名（任意）"},
        "diagnosis": {"type": "string", "description": "なぜこれを選んだかの説明（日本語2〜3文）", "required": True},
    }
    is_terminal = True

    def execute(self, state: AgentState, primary: str, diagnosis: str, secondary: str = "") -> ToolResult:
        result = {"primary": primary, "secondary": secondary, "diagnosis": diagnosis}
        return ToolResult(text_feedback="診断完了。", terminate=True, output=result)


# ------------------------------------------------------------------
# フェーズ3: フレームワークツール
# ------------------------------------------------------------------

class AskClarificationTool(Tool):
    name = "ask_clarification"
    description = "PMに1つだけ質問する。"
    parameters = {
        "question": {"type": "string", "description": "1つの質問。", "required": True},
    }

    def execute(self, state: AgentState, question: str) -> ToolResult:
        count = state.custom.get("clarification_count", 0)
        if count >= 1:
            return ToolResult(text_feedback="質問済み。今すぐ give_perspective を呼ぶこと。")
        state.custom["clarification_count"] = count + 1
        print(f"\n  {question}")
        answer = input("  >>> ")
        return ToolResult(text_feedback=f"PMの回答: {answer}")


class GivePerspectiveTool(Tool):
    name = "give_perspective"
    description = "哲学的な視点をPMに伝えてセッションを終了する。"
    parameters = {
        "perspective": {"type": "string", "description": "哲学的な視点テキスト。",   "required": True},
        "key_insight": {"type": "string", "description": "最重要インサイト1文。", "required": True},
    }
    is_terminal = True

    def execute(self, state: AgentState, perspective: str, key_insight: str) -> ToolResult:
        return ToolResult(
            text_feedback="視点を記録しました。",
            terminate=True,
            output={"perspective": perspective, "key_insight": key_insight},
        )


# ------------------------------------------------------------------
# 各フェーズの実行関数
# ------------------------------------------------------------------

def run_philosophy_discovery(problem: str, llm: LLMClient) -> dict:
    """フェーズ1: PMの哲学を発見する。"""
    system_prompt = (_PROMPTS_DIR / "philosophy_discovery_agent.txt").read_text()
    loop = AgentLoop(
        llm_client=SpinnerLLMClient(llm, message="Philosophizing"),
        tools=[AskQuestionTool(), SummarizePhilosophyTool()],
        system_prompt=system_prompt,
        max_turns=12,
    )
    result = loop.run(f"PMの課題: {problem}")
    return result.output or {}


def run_diagnostic(problem: str, philosophy: dict, llm: LLMClient) -> dict:
    """フェーズ2: 最適なフレームワークを診断する。"""
    system_prompt = (_PROMPTS_DIR / "diagnostic_agent.txt").read_text()
    philosophy_text = (
        f"価値観: {philosophy.get('values', '')}\n"
        f"成功の定義: {philosophy.get('north_star', '')}\n"
        f"犠牲にできないもの: {philosophy.get('constraints', '')}\n"
        f"恐れている失敗: {philosophy.get('fears', '')}"
    )
    initial_message = f"PMの課題:\n{problem}\n\nPMの哲学:\n{philosophy_text}"
    loop = AgentLoop(
        llm_client=SpinnerLLMClient(llm, message="Philosophizing"),
        tools=[SelectFrameworksTool()],
        system_prompt=system_prompt,
        max_turns=4,
    )
    result = loop.run(initial_message)
    return result.output or {}


def run_framework_agent(framework: str, problem: str, philosophy: dict, llm: LLMClient) -> dict:
    """フェーズ3: 指定されたフレームワークで分析する。"""
    prompt_file = FRAMEWORK_PROMPTS.get(framework)
    if not prompt_file:
        return {}

    philosophy_text = (
        f"価値観: {philosophy.get('values', '')}\n"
        f"成功の定義: {philosophy.get('north_star', '')}\n"
        f"犠牲にできないもの: {philosophy.get('constraints', '')}\n"
        f"恐れている失敗: {philosophy.get('fears', '')}"
    )
    template = (_PROMPTS_DIR / prompt_file).read_text()
    system_prompt = template.replace("{philosophy}", philosophy_text)

    label = FRAMEWORK_LABELS.get(framework, framework)
    loop = AgentLoop(
        llm_client=SpinnerLLMClient(llm, message="Philosophizing"),
        tools=[AskClarificationTool(), GivePerspectiveTool()],
        system_prompt=system_prompt,
        max_turns=6,
    )
    result = loop.run(problem)
    return result.output or {}


# ------------------------------------------------------------------
# メイン
# ------------------------------------------------------------------

def main():
    llm = OpenAICompatibleClient(
        model=os.environ.get("LLM_MODEL", "gpt-4o"),
        server_url=os.environ.get("LLM_SERVER_URL"),
        api_key=os.environ.get("OPENAI_API_KEY", "none"),
    )

    print("=" * 60)
    print("  PM意思決定支援エージェント")
    print("=" * 60)
    print()
    problem = input("意思決定の悩みを入力してください:\n>>> ")
    print()

    # フェーズ1: 哲学発見
    print(f"\n{'─' * 20} フェーズ1: あなたの価値観を理解します {'─' * 20}")
    philosophy = run_philosophy_discovery(problem, llm)

    print("\n  【発見した価値観】")
    print(f"  大事にしていること: {philosophy.get('values', '')}")
    print(f"  成功の定義:         {philosophy.get('north_star', '')}")
    print(f"  犠牲にできないもの: {philosophy.get('constraints', '')}")
    print(f"  恐れている失敗:     {philosophy.get('fears', '')}")

    # フェーズ2: 診断
    print(f"\n{'─' * 20} フェーズ2: 最適なフレームワークを診断します {'─' * 20}")
    diagnosis_result = run_diagnostic(problem, philosophy, llm)

    primary = diagnosis_result.get("primary", "")
    secondary = diagnosis_result.get("secondary", "")
    diagnosis = diagnosis_result.get("diagnosis", "")

    selected = [f for f in [primary, secondary] if f and f in FRAMEWORK_PROMPTS]

    print(f"\n  【診断結果】")
    print(f"  {diagnosis}")
    print(f"\n  適用するフレームワーク: {' + '.join(FRAMEWORK_LABELS.get(f, f) for f in selected)}")

    # フェーズ3: フレームワーク適用
    print(f"\n{'─' * 20} フェーズ3: 哲学的分析 {'─' * 20}")
    results = []
    for framework in selected:
        label = FRAMEWORK_LABELS.get(framework, framework)
        print(f"\n  ▶ {label}")
        output = run_framework_agent(framework, problem, philosophy, llm)
        perspective = output.get("perspective", "（応答なし）")
        key_insight = output.get("key_insight", "")
        print(f"\n{perspective}")
        results.append((label, perspective, key_insight))

    # サマリー
    print(f"\n{'=' * 60}")
    print("  キーインサイト")
    print("=" * 60)
    for label, _, insight in results:
        print(f"  [{label}] {insight}")
    print()


if __name__ == "__main__":
    main()
