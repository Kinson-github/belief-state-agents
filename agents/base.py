"""Base agent interface and shared utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentStepResult:
    """Everything an agent produces on a single step."""
    action: str
    thought: str = ""
    # For belief-probe evaluation: the agent's current belief about world state.
    # Architecture A: last Thought text
    # Architecture B: retrieved memory + last Thought
    # Architecture C: Observer-Planner output
    belief_text: str = ""
    # Token accounting
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentBase(ABC):
    """Minimal agent interface — every architecture implements this."""

    def __init__(self, llm_client: Any, config: dict):
        self.llm = llm_client
        self.config = config
        self._step_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_llm_calls = 0

    @abstractmethod
    def reset(self, task_description: str, initial_obs: str) -> None:
        """Prepare for a new episode."""

    @abstractmethod
    def step(self, observation: str) -> AgentStepResult:
        """Given a new observation, return the next action + metadata."""

    # ------------------------------------------------------------------
    # Budget tracking
    # ------------------------------------------------------------------
    def _record_tokens(self, result: AgentStepResult) -> None:
        self._step_count += 1
        self._total_input_tokens += result.input_tokens
        self._total_output_tokens += result.output_tokens
        self._total_llm_calls += result.llm_calls

    def get_budget_summary(self) -> dict:
        return {
            "steps": self._step_count,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "total_llm_calls": self._total_llm_calls,
        }

    @property
    def name(self) -> str:
        return self.__class__.__name__
