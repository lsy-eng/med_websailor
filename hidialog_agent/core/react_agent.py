# hidialog_agent/core/react_agent.py
from .rag_tool import RAGTool
from .tool_registry import ToolRegistry
from .memory_manager import MemoryManager
from ..utils.logger import Logger
from ..utils.config import (
    MODEL_NAME,
    REACT_LLM_BASE_URL,
    OPENAI_API_KEY,
)
from openai import OpenAI


class ReActAgent:
    def __init__(
        self,
        rag_tool: RAGTool,
        kg_tool=None,
        llm_base_url: str = REACT_LLM_BASE_URL,
        llm_api_key: str = OPENAI_API_KEY,
    ):
        self.memory = MemoryManager()
        self.rag_tool = rag_tool
        self.kg_tool = kg_tool
        self.logger = Logger()
        self.tool_registry = ToolRegistry()
        self.llm_client = OpenAI(api_key=llm_api_key, base_url=llm_base_url)
        if self.rag_tool:
            self.tool_registry.register_tool(
                "RAGSearch",
                self.rag_tool.query, 
                "Search for relevant text snippets from the local corpus",
            )
        if self.kg_tool:
            self.tool_registry.register_tool(
                "KGSearch",
                self.kg_tool.query,
                "Query medical knowledge graph triplets by extracted entities",
            )

    def _llm_call(self, prompt: str) -> str:
        messages = [
            {
                "role": "system",
                "content": "You are a professional medical expert with extensive clinical experience.",
            },
            {"role": "user", "content": prompt},
        ]

        response = self.llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0,
        )
        return response.choices[0].message.content.strip()

    def _build_prompt(self, question: str, context: str, last_observation: str) -> str:
        """
        构建 ReAct prompt
        - 只生成下一步 Reasoning + Action / Reasoning + FINAL_ANSWER
        - Observation 由外部提供
        """
        tools_description = self.tool_registry.available_tools_description()

        return f"""
You are a professional medical AI agent with clinical experience.
Follow a structured ReAct chain to solve the problem below.

Instructions:
- Output only the NEXT step.
- Each step must include:
    1. Reasoning: <your reasoning text>
    2. Action: <ToolName(parameters)> OR None if no action
- Do NOT generate the entire chain or final answer yet, unless ready.
- Observation from previous step: {last_observation}

Available tools:
{tools_description}

History of previous steps:
{context}

Current question:
{question}

Output the next step ONLY. If no further step is needed, output:
FINAL_ANSWER: <your answer>
"""

    def run(self, question: str) -> str:
        """
        逐步执行 ReAct 代理
        Observation 由外部提供
        日志按 ReAct 风格输出每轮：Reasoning / Action / Observation
        """
        context = ""
        observation = ""  # 初始没有 Observation
        step_idx = 1

        while True:
            prompt = self._build_prompt(question, context, observation)
            output = self._llm_call(prompt).strip()

            # 解析 Reasoning / Action / FINAL_ANSWER
            reasoning, action, final_answer = "", "", ""
            for line in output.splitlines():
                line_lower = line.lower()
                if line_lower.startswith("reasoning:"):
                    reasoning = line.split(":", 1)[1].strip()
                elif line_lower.startswith("action:"):
                    action = line.split(":", 1)[1].strip()
                elif line_lower.startswith("final_answer:"):
                    final_answer = line.split(":", 1)[1].strip()

            # 执行动作生成 Observation
            if final_answer:
                # FINAL_ANSWER 也输出 Reasoning
                print(f"\n[Step {step_idx}] ReAct Step Output (FINAL):")
                print(f"🧠 Reasoning: {reasoning}")
                print(f"⚡ Action: {action}")
                print(f"📝 Observation: {observation}\n")
                self.logger.info(f"[Step {step_idx}] FINAL_ANSWER: {final_answer}")
                return final_answer

            if action and "(" in action and action.endswith(")"):
                tool_name = action.split("(", 1)[0].strip()
                raw_param = action.split("(", 1)[1][:-1].strip()
                if raw_param.startswith(("'", '"')) and raw_param.endswith(("'", '"')):
                    raw_param = raw_param[1:-1]
                observation = self.tool_registry.call_tool(tool_name, raw_param)
            elif action and action.lower() != "none":
                observation = f"未知工具 {action}"
            else:
                observation = "None"

            # 打印 ReAct 风格日志
            print(f"\n[Step {step_idx}] ReAct Step Output:")
            print(f"🧠 Reasoning: {reasoning}")
            print(f"⚡ Action: {action}")
            print(f"📝 Observation: {observation}\n")

            # 更新上下文
            context += f"\nReasoning: {reasoning}\nAction: {action}\nObservation: {observation}"
            step_idx += 1
