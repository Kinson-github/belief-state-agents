"""Architecture B: Single-Agent ReAct + External Memory.

Same ReAct loop as Architecture A, but with a structured external
memory store.  After each step, the agent writes memory entries.
Before each step, relevant entries are retrieved and injected into
the prompt.

The key design goal: give the single agent the same "belief state
capacity" that Architecture C gets via the Observer-Planner, so that
any remaining performance gap must come from role specialization, not
from having more stored context.
"""

from __future__ import annotations

import json
from typing import Any

from agents.base import AgentBase, AgentStepResult
from agents.llm_client import LLMClient
from agents.memory.external_memory import ExternalMemory, EntryType

SYSTEM_PROMPT = """\
You are an agent that solves tasks by interleaving Thought, Action, and Memory.
You maintain an external memory of important facts.

You MUST respond in this EXACT format (three lines only):
Thought: <one sentence of reasoning>
Action: <action copied exactly from Available actions list>
Memory: <JSON list of memory updates, or empty list []>

Each memory update: {"key": "short_id", "content": "fact", "type": "world_state|subgoal_progress|constraint"}

Memory types:
- "world_state": object locations, attributes, room contents
- "subgoal_progress": what has been done, what remains
- "constraint": actions that FAILED, objects that CANNOT be picked up/used, strategies that do NOT work

CRITICAL RULES:
- Your Action line MUST contain one action copied EXACTLY from the "Available actions" list. Nothing else.
- Do NOT write explanations or anything beyond the three lines above.
- Do NOT invent actions. Only pick from the Available actions list.
- When the observation shows a DIFFERENT result than what you intended (e.g., you tried to take X but got Y), you MUST write a constraint memory entry recording this failure.
- When you notice you are repeating the same actions without progress, write a constraint and try a different strategy.
"""


class ReActMemoryAgent(AgentBase):
    """Architecture B — ReAct with structured external memory."""

    def __init__(self, llm_client: LLMClient, config: dict):
        super().__init__(llm_client, config)
        self.history_window: int = config.get("history_window", 6)
        self.memory_query_top_k: int = config.get("memory_query_top_k", 5)
        self.memory = ExternalMemory(
            max_entries=config.get("memory_max_entries", 50),
            max_total_tokens=config.get("memory_max_tokens", 2000),
        )
        self._history: list[dict[str, str]] = []
        self._task_description: str = ""

    def reset(self, task_description: str, initial_obs: str) -> None:
        self._task_description = task_description
        self._history = []
        self._last_action = ""
        self.memory.clear()
        self._step_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_llm_calls = 0
        self._history.append({"role": "user", "content": f"Observation: {initial_obs}"})

    def step(self, observation: str) -> AgentStepResult:
        if self._step_count > 0:
            # Include the previous action so the agent can see action→result pairs
            obs_text = f"Observation: {observation}"
            if self._last_action:
                obs_text = f"Your previous action: {self._last_action}\n{obs_text}"
            self._history.append({"role": "user", "content": obs_text})

        # Retrieve relevant memory
        retrieved = self.memory.query(observation, top_k=self.memory_query_top_k)
        memory_text = self.memory.to_text(retrieved)

        messages = self._build_messages(memory_text)
        resp = self.llm.generate(messages)

        thought, action, mem_updates = _parse_react_memory_output(resp.text)

        # Write memory updates
        for update in mem_updates:
            entry_type = _str_to_entry_type(update.get("type", "world_state"))
            self.memory.write(
                key=update["key"],
                content=update["content"],
                entry_type=entry_type,
                step=self._step_count,
            )

        self._history.append({"role": "assistant", "content": resp.text})
        self._last_action = action

        # Belief text = retrieved memory + current thought
        belief_text = f"Retrieved Memory:\n{memory_text}\n\nCurrent Thought:\n{thought}"

        result = AgentStepResult(
            action=action,
            thought=thought,
            belief_text=belief_text,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            llm_calls=1,
            metadata={"memory_entries": len(self.memory.entries)},
        )
        self._record_tokens(result)
        return result

    def _build_messages(self, memory_text: str) -> list[dict[str, str]]:
        system = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Task: {self._task_description}"
        )
        # Inject memory before the recent history
        memory_msg = {"role": "user", "content": f"Retrieved Memory:\n{memory_text}"}
        window = self._history[-self.history_window * 2 :]
        return [{"role": "system", "content": system}, memory_msg] + window


def _parse_react_memory_output(text: str) -> tuple[str, str, list[dict]]:
    """Extract Thought, Action, and Memory updates."""
    thought = ""
    action = ""
    memory_raw = ""

    for line in text.strip().split("\n"):
        ls = line.strip()
        if ls.lower().startswith("thought:"):
            thought = ls[len("thought:"):].strip()
        elif ls.lower().startswith("action:"):
            action = ls[len("action:"):].strip()
        elif ls.lower().startswith("memory:"):
            memory_raw = ls[len("memory:"):].strip()

    # Parse memory JSON
    mem_updates: list[dict] = []
    if memory_raw:
        try:
            parsed = json.loads(memory_raw)
            if isinstance(parsed, list):
                mem_updates = parsed
        except json.JSONDecodeError:
            pass  # Silently skip malformed memory

    if not action:
        action = text.strip().split("\n")[-1].strip()

    return thought, action, mem_updates


def _str_to_entry_type(s: str) -> EntryType:
    mapping = {
        "world_state": EntryType.WORLD_STATE,
        "subgoal_progress": EntryType.SUBGOAL_PROGRESS,
        "constraint": EntryType.CONSTRAINT,
    }
    return mapping.get(s, EntryType.WORLD_STATE)
