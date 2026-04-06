"""Structured belief state for Architecture C (Observer-Planner).

The Observer-Planner writes to this; the Executor reads from it.
Unlike ExternalMemory, this is a *single structured document* that
gets overwritten each planning cycle, not a growing log.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BeliefState:
    """The Observer-Planner's output, consumed by the Executor."""

    # What the agent believes about the world right now
    world_state: str = ""
    # Current subgoal and progress toward it
    current_subgoal: str = ""
    subgoal_progress: str = ""
    # High-level plan: ordered list of remaining subgoals
    plan: list[str] = field(default_factory=list)
    # Known constraints or failures to avoid
    constraints: list[str] = field(default_factory=list)
    # Step at which this belief was last updated
    last_updated_step: int = 0

    def to_text(self) -> str:
        """Serialize to text for the Executor's prompt."""
        parts = [
            f"## World State\n{self.world_state}",
            f"\n## Current Subgoal\n{self.current_subgoal}",
            f"\n## Subgoal Progress\n{self.subgoal_progress}",
        ]
        if self.plan:
            plan_str = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(self.plan))
            parts.append(f"\n## Remaining Plan\n{plan_str}")
        if self.constraints:
            cons_str = "\n".join(f"  - {c}" for c in self.constraints)
            parts.append(f"\n## Constraints\n{cons_str}")
        return "\n".join(parts)

    def from_llm_output(self, text: str, step: int) -> None:
        """Parse structured belief from Observer-Planner's output.

        Expected format (flexible — parser is best-effort):
            ## World State
            ...
            ## Current Subgoal
            ...
            ## Subgoal Progress
            ...
            ## Remaining Plan
            1. ...
            2. ...
            ## Constraints
            - ...
        """
        self.last_updated_step = step
        sections = _split_sections(text)

        self.world_state = sections.get("world state", self.world_state)
        self.current_subgoal = sections.get("current subgoal", self.current_subgoal)
        self.subgoal_progress = sections.get("subgoal progress", self.subgoal_progress)

        if "remaining plan" in sections:
            self.plan = _parse_numbered_list(sections["remaining plan"])
        if "constraints" in sections:
            self.constraints = _parse_bullet_list(sections["constraints"])

    @property
    def tokens_estimate(self) -> int:
        return len(self.to_text()) // 4


def _split_sections(text: str) -> dict[str, str]:
    """Split markdown-headed text into {heading_lower: body}."""
    import re
    parts: dict[str, str] = {}
    current_heading = ""
    current_lines: list[str] = []

    for line in text.split("\n"):
        m = re.match(r"^#{1,3}\s+(.+)", line)
        if m:
            if current_heading:
                parts[current_heading] = "\n".join(current_lines).strip()
            current_heading = m.group(1).strip().lower()
            current_lines = []
        else:
            current_lines.append(line)

    if current_heading:
        parts[current_heading] = "\n".join(current_lines).strip()
    return parts


def _parse_numbered_list(text: str) -> list[str]:
    import re
    items = re.findall(r"\d+\.\s+(.+)", text)
    return items if items else [text.strip()]


def _parse_bullet_list(text: str) -> list[str]:
    import re
    items = re.findall(r"[-*]\s+(.+)", text)
    return items if items else [text.strip()]
