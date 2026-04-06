"""Base environment interface.

All environments expose a unified text-based interface so that agents
are environment-agnostic.  Ground-truth state access is provided for
belief-probe evaluation only — agents never see it during rollout.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class EnvBase(ABC):
    """Minimal text-environment interface."""

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    @abstractmethod
    def reset(self, task_id: str | None = None) -> str:
        """Reset the environment; return the initial observation string."""

    @abstractmethod
    def step(self, action: str) -> StepResult:
        """Execute *action* and return the result."""

    # ------------------------------------------------------------------
    # Evaluation helpers (not available to agents at runtime)
    # ------------------------------------------------------------------
    @abstractmethod
    def get_ground_truth_state(self) -> dict[str, Any]:
        """Return the full, ground-truth world state for belief probes.

        Typical keys:
          - objects: list of {name, location, attributes}
          - agent_location: str
          - hidden_variables: dict  (e.g. temperature, chemical state)
          - goal_progress: dict     (subgoals completed / remaining)
        """

    @abstractmethod
    def get_optimal_next_actions(self, k: int = 3) -> list[str]:
        """Return the next *k* actions from an oracle plan (for Probe 2)."""

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def task_description(self) -> str:
        """Natural-language description of the current task."""

    @property
    @abstractmethod
    def max_steps(self) -> int:
        """Episode step budget."""

    @property
    def name(self) -> str:
        return self.__class__.__name__
