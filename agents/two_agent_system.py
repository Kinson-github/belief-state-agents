"""Architecture C: Two-Agent Observer-Planner + Executor.

Observer-Planner: receives observations, maintains a structured belief
state, and emits a plan.  Does NOT choose actions directly.

Executor: receives the belief state + current observation and picks
the next action.  Does NOT see full history.

Communication: only through the BeliefState object — no free-form
message passing between agents.
"""

from __future__ import annotations

from typing import Any

from agents.base import AgentBase, AgentStepResult
from agents.llm_client import LLMClient
from agents.memory.belief_state import BeliefState

# ---------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------
OBSERVER_PLANNER_SYSTEM = """\
You are the Observer-Planner in a two-agent system.
Your role is to maintain an accurate belief about the world and produce a plan.
You do NOT choose actions — the Executor does that.

Given the previous belief state and recent observations, output an UPDATED
belief state in this exact format:

## World State
<what you believe about all object locations, attributes, agent location>

## Current Subgoal
<the immediate subgoal the Executor should work on>

## Subgoal Progress
<how far along the current subgoal is — what's done, what remains>

## Remaining Plan
1. <next subgoal after current>
2. <...>

## Constraints
- <any discovered constraints, failed actions, or things to avoid>

CRITICAL RULES:
- Each observation includes an "Available actions" list. Your plan and subgoals
  MUST only reference actions that appear in these lists. If an action is not
  available (e.g., you cannot "take" an object that is not "pickupable"),
  do NOT include it in the plan.
- If a planned action failed or was not available, record it as a Constraint
  and revise the plan accordingly.
- Be concise but thorough. Focus on decision-relevant information.
- Update beliefs based on new observations — do not simply repeat old beliefs
  if they are contradicted by new evidence.
"""

EXECUTOR_SYSTEM = """\
You are the Executor in a two-agent system.
The Observer-Planner has provided you with a belief state and a plan.
Your job is to choose the single best next action.

You MUST respond in this EXACT format (two lines only):
Thought: <one sentence of reasoning>
Action: <action copied exactly from Available actions list>

CRITICAL RULES:
- Your Action line MUST contain one action copied EXACTLY from the "Available actions" list. Nothing else.
- Do NOT write explanations, paragraphs, or anything beyond the two lines above.
- Do NOT invent actions. Only pick from the Available actions list.
"""


class TwoAgentSystem(AgentBase):
    """Architecture C — Observer-Planner + Executor."""

    def __init__(self, llm_client: LLMClient, config: dict):
        super().__init__(llm_client, config)
        # How often the Observer-Planner re-plans (every N steps)
        self.replan_interval: int = config.get("replan_interval", 1)
        # How many recent observations the Observer-Planner sees
        self.obs_window: int = config.get("obs_window", 10)

        self._belief = BeliefState()
        self._obs_history: list[str] = []
        self._task_description: str = ""

    def reset(self, task_description: str, initial_obs: str) -> None:
        self._task_description = task_description
        self._belief = BeliefState()
        self._obs_history = [initial_obs]
        self._last_action = ""
        self._step_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_llm_calls = 0

    def step(self, observation: str) -> AgentStepResult:
        if self._step_count > 0:
            # Record BOTH the executor's last action AND the resulting observation
            # so Observer-Planner can see what was tried and what happened
            self._obs_history.append(
                f"Action taken: {self._last_action}\nResult: {observation}"
            )
        else:
            self._obs_history.append(observation)

        total_in = 0
        total_out = 0
        total_calls = 0

        # --- Observer-Planner phase (runs every replan_interval steps) ---
        if self._step_count % self.replan_interval == 0:
            op_resp = self._run_observer_planner()
            self._belief.from_llm_output(op_resp.text, self._step_count)
            total_in += op_resp.input_tokens
            total_out += op_resp.output_tokens
            total_calls += 1

        # --- Executor phase ---
        ex_resp = self._run_executor(observation)
        thought, action = _parse_executor_output(ex_resp.text)
        self._last_action = action  # save for next step's obs_history
        total_in += ex_resp.input_tokens
        total_out += ex_resp.output_tokens
        total_calls += 1

        result = AgentStepResult(
            action=action,
            thought=thought,
            belief_text=self._belief.to_text(),  # For Probe: belief = OP output
            input_tokens=total_in,
            output_tokens=total_out,
            llm_calls=total_calls,
            metadata={
                "replanned": self._step_count % self.replan_interval == 0,
                "belief_tokens": self._belief.tokens_estimate,
            },
        )
        self._record_tokens(result)
        return result

    # ------------------------------------------------------------------
    # Sub-agent calls
    # ------------------------------------------------------------------
    def _run_observer_planner(self):
        recent_obs = self._obs_history[-self.obs_window :]
        obs_text = "\n".join(
            f"Step {i}: {obs}"
            for i, obs in enumerate(recent_obs, start=max(0, len(self._obs_history) - self.obs_window))
        )

        messages = [
            {
                "role": "system",
                "content": (
                    f"{OBSERVER_PLANNER_SYSTEM}\n\n"
                    f"Task: {self._task_description}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Previous Belief State:\n{self._belief.to_text()}\n\n"
                    f"Recent Observations:\n{obs_text}\n\n"
                    f"Produce the updated belief state."
                ),
            },
        ]
        return self.llm.generate(messages)

    def _run_executor(self, current_obs: str):
        messages = [
            {
                "role": "system",
                "content": (
                    f"{EXECUTOR_SYSTEM}\n\n"
                    f"Task: {self._task_description}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Belief State from Observer-Planner:\n"
                    f"{self._belief.to_text()}\n\n"
                    f"Current Observation:\n{current_obs}\n\n"
                    f"Choose your action."
                ),
            },
        ]
        return self.llm.generate(messages)


def _parse_executor_output(text: str) -> tuple[str, str]:
    thought = ""
    action = ""
    for line in text.strip().split("\n"):
        ls = line.strip()
        if ls.lower().startswith("thought:"):
            thought = ls[len("thought:"):].strip()
        elif ls.lower().startswith("action:"):
            action = ls[len("action:"):].strip()
    if not action:
        for line in text.strip().split("\n"):
            line = line.strip()
            if line and len(line) < 60 and not line.startswith("Thought"):
                action = line
                break
    if not action:
        action = "look"
    return thought, action
