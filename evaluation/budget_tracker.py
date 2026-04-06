"""Token and tool budget tracker.

Ensures fair comparison across architectures by tracking and
optionally enforcing matched budgets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepBudget:
    """Budget consumed in a single step."""
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    env_calls: int = 1  # every step makes exactly 1 env call


@dataclass
class BudgetTracker:
    """Tracks cumulative budget and checks fairness across runs."""

    agent_name: str = ""
    # Per-step records
    steps: list[StepBudget] = field(default_factory=list)

    def record_step(
        self,
        input_tokens: int,
        output_tokens: int,
        llm_calls: int,
        env_calls: int = 1,
    ) -> None:
        self.steps.append(StepBudget(input_tokens, output_tokens, llm_calls, env_calls))

    @property
    def total_input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.steps)

    @property
    def total_output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    @property
    def total_llm_calls(self) -> int:
        return sum(s.llm_calls for s in self.steps)

    @property
    def total_env_calls(self) -> int:
        return sum(s.env_calls for s in self.steps)

    @property
    def mean_input_tokens_per_step(self) -> float:
        return self.total_input_tokens / len(self.steps) if self.steps else 0

    @property
    def mean_output_tokens_per_step(self) -> float:
        return self.total_output_tokens / len(self.steps) if self.steps else 0

    def summary(self) -> dict[str, Any]:
        return {
            "agent": self.agent_name,
            "n_steps": len(self.steps),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_llm_calls": self.total_llm_calls,
            "total_env_calls": self.total_env_calls,
            "mean_input_per_step": round(self.mean_input_tokens_per_step, 1),
            "mean_output_per_step": round(self.mean_output_tokens_per_step, 1),
        }

    def reset(self) -> None:
        self.steps.clear()


def compare_budgets(trackers: list[BudgetTracker]) -> dict[str, Any]:
    """Compare budgets across architectures; flag imbalances.

    Returns a report dict with per-agent summaries and a fairness
    assessment.  The 'fair' flag is True if no agent exceeds 1.2x
    the minimum on any metric.
    """
    if not trackers:
        return {"fair": True, "agents": []}

    summaries = [t.summary() for t in trackers]

    # Check fairness: each metric should be within 20% of the minimum
    metrics_to_check = [
        "total_input_tokens", "total_output_tokens", "total_llm_calls"
    ]
    fair = True
    warnings: list[str] = []

    for metric in metrics_to_check:
        values = [s[metric] for s in summaries]
        if not any(values):
            continue
        min_val = min(v for v in values if v > 0) if any(v > 0 for v in values) else 1
        for s in summaries:
            ratio = s[metric] / max(min_val, 1)
            if ratio > 1.2:
                fair = False
                warnings.append(
                    f"{s['agent']} uses {ratio:.1f}x the minimum {metric} "
                    f"({s[metric]} vs {min_val})"
                )

    return {
        "fair": fair,
        "warnings": warnings,
        "agents": summaries,
    }
