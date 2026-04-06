"""Belief-state quality probes.

These probes measure how well each agent's belief state matches the
ground-truth world state.  This is the core measurement for the
hypothesis: do multi-agent systems win because they build better beliefs?

Three probes:
  1. World-State F1:  extract facts from belief text, compare to ground truth
  2. Subgoal Prediction: can the agent predict next actions?
  3. Hidden Variable Inference: can the agent infer unobserved state?
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents.llm_client import LLMClient


class BeliefProbe:
    """Evaluate belief quality using a judge LLM."""

    def __init__(self, judge_llm: LLMClient | None = None):
        self.judge = judge_llm
        # Track token cost of probing separately
        self.probe_input_tokens = 0
        self.probe_output_tokens = 0

    # ------------------------------------------------------------------
    # Probe 1: World-State F1
    # ------------------------------------------------------------------
    def world_state_f1(
        self,
        belief_text: str,
        ground_truth: dict[str, Any],
    ) -> float:
        """Compare agent's belief about objects/locations to ground truth.

        If a judge LLM is available, uses it for structured extraction.
        Otherwise, falls back to keyword matching.
        """
        if self.judge:
            return self._world_state_f1_llm(belief_text, ground_truth)
        return self._world_state_f1_keyword(belief_text, ground_truth)

    def _world_state_f1_keyword(
        self, belief_text: str, ground_truth: dict[str, Any]
    ) -> float:
        """Keyword-based F1 between belief and ground truth."""
        # Extract object names and locations from ground truth
        gt_facts: set[str] = set()
        for obj in ground_truth.get("objects", []):
            name = obj.get("name", "").lower()
            loc = obj.get("location", "").lower()
            if name:
                gt_facts.add(name)
            if name and loc:
                gt_facts.add(f"{name}_{loc}")

        agent_loc = ground_truth.get("agent_location", "").lower()
        if agent_loc:
            gt_facts.add(f"agent_{agent_loc}")

        # Extract mentioned facts from belief text
        belief_lower = belief_text.lower()
        belief_words = set(re.findall(r"\w+", belief_lower))

        if not gt_facts:
            return 1.0  # nothing to check

        # Precision: fraction of GT facts mentioned in belief
        hits = sum(1 for fact in gt_facts if _fact_mentioned(fact, belief_lower, belief_words))
        recall = hits / len(gt_facts) if gt_facts else 0.0

        # For precision, we'd need to extract predicted facts from belief —
        # with keyword matching we approximate as recall (conservative)
        # Full precision requires LLM judge
        precision = recall  # approximation
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def _world_state_f1_llm(
        self, belief_text: str, ground_truth: dict[str, Any]
    ) -> float:
        """Use judge LLM to extract structured facts and compute F1."""
        gt_str = json.dumps(ground_truth, indent=2)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a judge evaluating an agent's belief accuracy.\n"
                    "Extract factual claims from the agent's belief text, then compare "
                    "to the ground truth.\n"
                    "Output a JSON object: {\"precision\": float, \"recall\": float, \"f1\": float}\n"
                    "Only output the JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Agent's belief:\n{belief_text}\n\n"
                    f"Ground truth state:\n{gt_str}\n\n"
                    "Compute precision (fraction of agent's claims that are correct), "
                    "recall (fraction of ground truth facts the agent mentions), and F1."
                ),
            },
        ]

        resp = self.judge.generate(messages, max_output_tokens=200)
        self.probe_input_tokens += resp.input_tokens
        self.probe_output_tokens += resp.output_tokens

        try:
            result = json.loads(resp.text)
            return float(result.get("f1", 0.0))
        except (json.JSONDecodeError, ValueError):
            return 0.0

    # ------------------------------------------------------------------
    # Probe 2: Subgoal Prediction
    # ------------------------------------------------------------------
    def subgoal_prediction_accuracy(
        self,
        belief_text: str,
        optimal_next_actions: list[str],
    ) -> float:
        """Can the agent predict the next correct actions?

        Compares subgoals / planned actions in belief text against
        the oracle plan (from env.get_optimal_next_actions).
        """
        if not optimal_next_actions:
            return 1.0

        belief_lower = belief_text.lower()
        hits = 0
        for action in optimal_next_actions:
            # Check if the action or a close match appears in belief
            action_words = set(re.findall(r"\w+", action.lower()))
            if len(action_words) <= 1:
                if action.lower() in belief_lower:
                    hits += 1
            else:
                # Require majority of action words to be present
                overlap = sum(1 for w in action_words if w in belief_lower)
                if overlap >= len(action_words) * 0.5:
                    hits += 1

        return hits / len(optimal_next_actions)

    # ------------------------------------------------------------------
    # Probe 3: Hidden Variable Inference
    # ------------------------------------------------------------------
    def hidden_variable_accuracy(
        self,
        belief_text: str,
        hidden_variables: dict[str, Any],
    ) -> float:
        """Can the agent infer state that it hasn't directly observed?

        Best for ScienceWorld where temperature, phase, etc. are hidden.
        """
        if not hidden_variables:
            return 1.0

        belief_lower = belief_text.lower()
        correct = 0
        total = 0

        for var_name, var_value in hidden_variables.items():
            if var_value is None:
                continue
            total += 1
            val_str = str(var_value).lower()

            # Check if the variable's value is mentioned in belief
            if val_str in belief_lower:
                correct += 1
            elif isinstance(var_value, bool):
                # For booleans, check if the concept is mentioned correctly
                concept = var_name.replace("_", " ").lower()
                if var_value and concept in belief_lower:
                    correct += 1
                elif not var_value and f"not {concept}" in belief_lower:
                    correct += 1
            elif isinstance(var_value, (int, float)):
                # For numeric values, check if close value mentioned
                try:
                    numbers = re.findall(r"\d+\.?\d*", belief_lower)
                    for n in numbers:
                        if abs(float(n) - float(var_value)) / max(abs(float(var_value)), 1) < 0.15:
                            correct += 1
                            break
                except ValueError:
                    pass

        return correct / total if total > 0 else 1.0


def _fact_mentioned(fact: str, belief_lower: str, belief_words: set[str]) -> bool:
    """Check if a compound fact (e.g., 'apple_kitchen') is in belief text."""
    parts = fact.split("_")
    if len(parts) == 1:
        return parts[0] in belief_words
    # All parts should appear in belief text
    return all(p in belief_words for p in parts if len(p) > 2)
