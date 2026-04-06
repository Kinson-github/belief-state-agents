"""Architecture A: Single-Agent ReAct baseline.

Standard ReAct loop (Thought → Action → Observation) with a sliding
window over history.  No external memory.
"""

from __future__ import annotations

from typing import Any

from agents.base import AgentBase, AgentStepResult
from agents.llm_client import LLMClient

SYSTEM_PROMPT = """\
You are an agent that solves tasks by interleaving Thought and Action.

On each turn you receive an Observation from the environment.
You MUST respond in this EXACT format (two lines only):
Thought: <one sentence of reasoning>
Action: <action copied exactly from Available actions list>

CRITICAL RULES:
- Your Action line MUST contain one action copied EXACTLY from the "Available actions" list. Nothing else.
- Do NOT write explanations, paragraphs, or anything beyond the two lines above.
- Do NOT invent actions. Only pick from the Available actions list.
"""


class ReActAgent(AgentBase):
    """Architecture A — vanilla ReAct with sliding-window history."""

    def __init__(self, llm_client: LLMClient, config: dict):
        super().__init__(llm_client, config)
        self.history_window: int = config.get("history_window", 10)
        self._history: list[dict[str, str]] = []
        self._task_description: str = ""

    def reset(self, task_description: str, initial_obs: str) -> None:
        self._task_description = task_description
        self._history = []
        self._step_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_llm_calls = 0
        # Record initial observation
        self._history.append({"role": "user", "content": f"Observation: {initial_obs}"})

    def step(self, observation: str) -> AgentStepResult:
        # Append new observation (skip on first step — already in history)
        if self._step_count > 0:
            self._history.append({"role": "user", "content": f"Observation: {observation}"})

        messages = self._build_messages()
        resp = self.llm.generate(messages)

        thought, action = _parse_react_output(resp.text)

        # Append agent response to history
        self._history.append({"role": "assistant", "content": resp.text})

        result = AgentStepResult(
            action=action,
            thought=thought,
            belief_text=thought,  # For Probe: belief = last Thought
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            llm_calls=1,
        )
        self._record_tokens(result)
        return result

    def _build_messages(self) -> list[dict[str, str]]:
        system = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Task: {self._task_description}"
        )
        # Sliding window: keep only recent history
        window = self._history[-self.history_window * 2 :]  # *2 because user+assistant pairs
        return [{"role": "system", "content": system}] + window


def _parse_react_output(text: str) -> tuple[str, str]:
    """Extract Thought and Action from ReAct-formatted output."""
    thought = ""
    action = ""
    for line in text.strip().split("\n"):
        line_stripped = line.strip()
        if line_stripped.lower().startswith("thought:"):
            thought = line_stripped[len("thought:"):].strip()
        elif line_stripped.lower().startswith("action:"):
            action = line_stripped[len("action:"):].strip()
    # Fallback: if no Action parsed, try to find a short line that looks like a command
    if not action:
        for line in text.strip().split("\n"):
            line = line.strip()
            if line and len(line) < 60 and not line.startswith("Thought"):
                action = line
                break
    if not action:
        action = "look"
    return thought, action
