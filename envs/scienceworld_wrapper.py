"""ScienceWorld environment wrapper.

ScienceWorld provides longer-horizon science experiment tasks with
hidden variables (temperature, phase changes, etc.) — ideal for
testing belief-state quality on partially observable tasks.

Install: pip install scienceworld
Reference: https://github.com/allenai/ScienceWorld
"""

from __future__ import annotations

from typing import Any

from envs.base import EnvBase, StepResult


class ScienceWorldEnv(EnvBase):
    """Wrapper around ScienceWorld environment."""

    def __init__(self, config: dict | None = None):
        config = config or {}
        self._task_name: str = config.get("task_name", "boil")
        self._var_idx: int = config.get("variation_idx", 0)
        self._max_steps_cfg: int = config.get("max_steps", 100)
        self._env = None
        self._task_desc: str = ""
        self._step_count: int = 0
        self._gt_state: dict[str, Any] = {}
        self._admissible: list[str] = []

    def reset(self, task_id: str | None = None) -> str:
        self._step_count = 0
        try:
            return self._reset_real(task_id)
        except ImportError:
            return self._reset_mock(task_id)

    def step(self, action: str) -> StepResult:
        self._step_count += 1
        try:
            return self._step_real(action)
        except AttributeError:
            return self._step_mock(action)

    def get_ground_truth_state(self) -> dict[str, Any]:
        return dict(self._gt_state)

    def get_optimal_next_actions(self, k: int = 3) -> list[str]:
        return self._admissible[:k]

    @property
    def task_description(self) -> str:
        return self._task_desc

    @property
    def max_steps(self) -> int:
        return self._max_steps_cfg

    # ------------------------------------------------------------------
    # Real ScienceWorld backend
    # ------------------------------------------------------------------
    def _reset_real(self, task_id: str | None) -> str:
        from scienceworld import ScienceWorldEnv as SWEnv

        if self._env is None:
            self._env = SWEnv("")

        task_name = task_id or self._task_name
        self._env.load(task_name, self._var_idx)
        obs, info = self._env.reset()

        self._task_desc = self._env.taskDescription
        self._admissible = sorted(self._env.getValidActionObjectCombinations())
        self._update_gt_state_real()
        return obs

    def _step_real(self, action: str) -> StepResult:
        obs, reward, done, info = self._env.step(action)
        self._admissible = sorted(self._env.getValidActionObjectCombinations())
        self._update_gt_state_real()

        return StepResult(
            observation=obs,
            reward=float(reward),
            done=bool(done),
            info={"score": info.get("score", 0.0)},
        )

    def _update_gt_state_real(self) -> None:
        """Extract ground truth from ScienceWorld's internal state."""
        look_around = self._env.step("look around")[0] if self._env else ""
        inventory = self._env.step("inventory")[0] if self._env else ""

        self._gt_state = {
            "objects": [],  # ScienceWorld doesn't expose structured objects easily
            "agent_location": "unknown",
            "hidden_variables": {
                "description": look_around,
                "inventory": inventory,
            },
            "goal_progress": {},
            "admissible_commands": self._admissible[:20],
        }

    # ------------------------------------------------------------------
    # Mock backend
    # ------------------------------------------------------------------
    def _reset_mock(self, task_id: str | None) -> str:
        self._mock_state = {
            "location": "kitchen",
            "water_temp": 20.0,
            "water_container": "pot",
            "stove_on": False,
            "thermometer_reading": None,
        }
        self._task_desc = "Boil water and measure the temperature change."
        self._admissible = [
            "look around", "pick up pot", "pick up thermometer",
            "turn on stove", "put pot on stove", "use thermometer on pot",
            "wait", "focus on water in pot",
        ]
        self._update_gt_state_mock()

        return (
            "You are in a kitchen. There is a pot, a thermometer, a stove, "
            "and a sink. Your task is to: boil water and measure the temperature change."
        )

    def _step_mock(self, action: str) -> StepResult:
        s = self._mock_state
        action_lower = action.lower().strip()
        obs = ""
        reward = 0.0
        done = False

        if "turn on stove" in action_lower:
            s["stove_on"] = True
            obs = "You turn on the stove. The burner glows red."
        elif "put pot on stove" in action_lower:
            if s["stove_on"]:
                obs = "You place the pot on the stove. The water begins to heat."
            else:
                obs = "You place the pot on the cold stove."
        elif "wait" in action_lower:
            if s["stove_on"] and s["water_container"] == "pot":
                s["water_temp"] = min(100.0, s["water_temp"] + 20.0)
                if s["water_temp"] >= 100.0:
                    obs = "The water is boiling vigorously!"
                    reward = 0.5
                else:
                    obs = f"The water is heating up. It looks warm."
            else:
                obs = "Time passes."
        elif "thermometer" in action_lower:
            s["thermometer_reading"] = s["water_temp"]
            obs = f"The thermometer reads {s['water_temp']}°C."
            if s["water_temp"] >= 100.0:
                reward = 1.0
                done = True
                obs += " You have successfully measured boiling water!"
        elif "look" in action_lower:
            stove_state = "on" if s["stove_on"] else "off"
            obs = f"You are in the kitchen. The stove is {stove_state}. There is a pot and a thermometer."
        else:
            obs = "Nothing notable happens."

        if self._step_count >= self._max_steps_cfg:
            done = True

        self._update_gt_state_mock()
        return StepResult(observation=obs, reward=reward, done=done)

    def _update_gt_state_mock(self) -> None:
        s = self._mock_state
        self._gt_state = {
            "objects": [
                {"name": "pot", "location": "kitchen", "attributes": [f"contains water at {s['water_temp']}C"]},
                {"name": "thermometer", "location": "kitchen", "attributes": []},
                {"name": "stove", "location": "kitchen", "attributes": ["on" if s["stove_on"] else "off"]},
            ],
            "agent_location": s["location"],
            "hidden_variables": {
                "water_temperature": s["water_temp"],
                "is_boiling": s["water_temp"] >= 100.0,
                "thermometer_reading": s["thermometer_reading"],
            },
            "goal_progress": {
                "water_boiling": s["water_temp"] >= 100.0,
                "temperature_measured": s["thermometer_reading"] is not None and s["water_temp"] >= 100.0,
            },
        }
