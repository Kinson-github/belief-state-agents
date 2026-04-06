"""Core evaluation metrics for comparing architectures.

Tracks per-episode and aggregate metrics across runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EpisodeMetrics:
    """Metrics collected during a single episode rollout."""

    # Identity
    env_name: str = ""
    agent_name: str = ""
    task_id: str = ""

    # Task performance
    success: bool = False
    cumulative_reward: float = 0.0
    steps_taken: int = 0
    max_steps: int = 0

    # Cost
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_llm_calls: int = 0

    # Belief quality (filled by belief probes)
    belief_world_state_f1: list[float] = field(default_factory=list)
    belief_subgoal_accuracy: list[float] = field(default_factory=list)
    belief_hidden_var_accuracy: list[float] = field(default_factory=list)

    # Constraint violations
    constraint_violations: int = 0

    # Per-step details for analysis
    step_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_name": self.env_name,
            "agent_name": self.agent_name,
            "task_id": self.task_id,
            "success": self.success,
            "cumulative_reward": self.cumulative_reward,
            "steps_taken": self.steps_taken,
            "max_steps": self.max_steps,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_llm_calls": self.total_llm_calls,
            "mean_belief_world_f1": _safe_mean(self.belief_world_state_f1),
            "mean_belief_subgoal_acc": _safe_mean(self.belief_subgoal_accuracy),
            "mean_belief_hidden_acc": _safe_mean(self.belief_hidden_var_accuracy),
            "constraint_violations": self.constraint_violations,
        }


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> dict[str, Any]:
    """Compute aggregate statistics across episodes."""
    if not episodes:
        return {}

    n = len(episodes)
    successes = sum(1 for e in episodes if e.success)

    all_rewards = [e.cumulative_reward for e in episodes]
    all_steps = [e.steps_taken for e in episodes]
    all_in_tokens = [e.total_input_tokens for e in episodes]
    all_out_tokens = [e.total_output_tokens for e in episodes]
    all_calls = [e.total_llm_calls for e in episodes]

    # Belief quality: collect per-step scores across all episodes
    all_world_f1 = [s for e in episodes for s in e.belief_world_state_f1]
    all_subgoal = [s for e in episodes for s in e.belief_subgoal_accuracy]
    all_hidden = [s for e in episodes for s in e.belief_hidden_var_accuracy]

    return {
        "n_episodes": n,
        "success_rate": successes / n,
        "mean_reward": _safe_mean(all_rewards),
        "std_reward": _safe_std(all_rewards),
        "mean_steps": _safe_mean(all_steps),
        "mean_input_tokens": _safe_mean(all_in_tokens),
        "mean_output_tokens": _safe_mean(all_out_tokens),
        "mean_llm_calls": _safe_mean(all_calls),
        "mean_belief_world_f1": _safe_mean(all_world_f1),
        "mean_belief_subgoal_acc": _safe_mean(all_subgoal),
        "mean_belief_hidden_acc": _safe_mean(all_hidden),
        "total_constraint_violations": sum(e.constraint_violations for e in episodes),
    }


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _safe_mean(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5
