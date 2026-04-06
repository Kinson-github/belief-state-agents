"""ALFWorld environment wrapper.

Wraps the ALFWorld text-game interface into our unified EnvBase API.
Provides ground-truth state access for belief probes.

Install: pip install alfworld[full]
Then download data: alfworld-download

Reference: https://github.com/alfworld/alfworld
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from envs.base import EnvBase, StepResult


class ALFWorldEnv(EnvBase):
    """Wrapper around ALFWorld TextWorld environment."""

    def __init__(self, config: dict | None = None):
        config = config or {}
        self._data_path: str = config.get("data_path", "")
        self._max_steps: int = config.get("max_steps", 50)
        self._env = None
        self._game_state = None
        self._task_desc: str = ""
        self._step_count: int = 0
        self._admissible_commands: list[str] = []
        # Ground truth tracking
        self._gt_state: dict[str, Any] = {}

    def reset(self, task_id: str | None = None) -> str:
        """Reset ALFWorld environment.

        Falls back to mock mode if alfworld is not installed or data
        is not available.
        """
        self._step_count = 0
        self._use_mock = False
        try:
            return self._reset_real(task_id)
        except (ImportError, FileNotFoundError, Exception) as e:
            print(f"[ALFWorld] Falling back to mock mode: {e}")
            self._use_mock = True
            return self._reset_mock(task_id)

    def step(self, action: str) -> StepResult:
        self._step_count += 1
        if self._use_mock:
            return self._step_mock(action)
        try:
            return self._step_real(action)
        except Exception as e:
            print(f"[ALFWorld] Step error, using mock: {e}")
            self._use_mock = True
            return self._step_mock(action)

    def get_ground_truth_state(self) -> dict[str, Any]:
        return dict(self._gt_state)

    def get_optimal_next_actions(self, k: int = 3) -> list[str]:
        # ALFWorld provides admissible commands — use as proxy for oracle
        return self._admissible_commands[:k]

    @property
    def task_description(self) -> str:
        return self._task_desc

    @property
    def max_steps(self) -> int:
        return self._max_steps

    # ------------------------------------------------------------------
    # Real ALFWorld backend
    # ------------------------------------------------------------------
    def _build_alfworld_config(self) -> dict:
        """Build the config dict that AlfredTWEnv expects."""
        import os
        data_path = self._data_path or os.path.expanduser("~/.cache/alfworld/json_2.1.1")
        logic_path = os.path.expanduser("~/.cache/alfworld/logic")
        return {
            "general": {
                "training_method": "dagger",
            },
            "dataset": {
                "data_path": os.path.join(data_path, "train"),
                "eval_id_data_path": os.path.join(data_path, "valid_seen"),
                "eval_ood_data_path": os.path.join(data_path, "valid_unseen"),
                "num_train_games": -1,
                "num_eval_games": -1,  # -1 = use all
            },
            "env": {
                "type": "AlfredTWEnv",
                "task_types": [1, 2, 3, 4, 5, 6],  # all task types
                "expert_type": "handcoded",
                "goal_desc_human_anns_prob": 0,
                "domain_randomization": False,
            },
            "logic": {
                "domain": os.path.join(logic_path, "alfred.pddl"),
                "grammar": os.path.join(logic_path, "alfred.twl2"),
            },
            "dagger": {
                "training": {
                    "max_nb_steps_per_episode": self._max_steps,
                },
            },
        }

    def _reset_real(self, task_id: str | None) -> str:
        from alfworld.agents.environment import get_environment

        if self._env is None:
            alf_config = self._build_alfworld_config()
            EnvClass = get_environment("AlfredTWEnv")
            tw_env = EnvClass(alf_config, train_eval="eval_out_of_distribution")
            self._env = tw_env.init_env(batch_size=1)

        obs, info = self._env.reset()
        obs_text = obs[0]
        self._task_desc = self._extract_task(obs_text)
        self._admissible_commands = info.get("admissible_commands", [[]])[0]
        self._update_gt_state(obs_text, info)
        return obs_text

    def _step_real(self, action: str) -> StepResult:
        obs, scores, dones, infos = self._env.step([action])
        obs_text = obs[0]
        done = dones[0]
        score = scores[0]
        self._admissible_commands = infos.get("admissible_commands", [[]])[0]
        self._update_gt_state(obs_text, infos)

        return StepResult(
            observation=obs_text,
            reward=float(score),
            done=bool(done),
            info={"admissible_commands": self._admissible_commands},
        )

    # ------------------------------------------------------------------
    # Mock backend (for development without ALFWorld installed)
    # ------------------------------------------------------------------
    def _reset_mock(self, task_id: str | None) -> str:
        self._mock_step = 0
        self._mock_done = False
        self._mock_objects = {
            "kitchen": ["knife", "pot", "apple", "stove"],
            "living_room": ["sofa", "remote", "lamp"],
            "bedroom": ["bed", "pillow", "alarm_clock"],
        }
        self._mock_location = "kitchen"
        self._mock_inventory: list[str] = []

        self._task_desc = "Put a clean apple in the fridge."
        self._admissible_commands = [
            "take apple from counter",
            "go to living_room",
            "go to bedroom",
            "look",
            "inventory",
        ]

        obs = (
            "You are in the kitchen. You see a counter with a knife, a pot, "
            "and an apple on it. There is a stove and a fridge here.\n\n"
            f"Your task is to: {self._task_desc}"
        )
        self._update_gt_state_mock()
        return obs

    def _step_mock(self, action: str) -> StepResult:
        self._mock_step += 1
        action_lower = action.lower().strip()

        obs = f"You performed: {action}. "
        reward = 0.0
        done = False

        if "go to" in action_lower:
            dest = action_lower.replace("go to", "").strip()
            if dest in self._mock_objects:
                self._mock_location = dest
                items = ", ".join(self._mock_objects[dest])
                obs += f"You are now in the {dest}. You see: {items}."
            else:
                obs += f"You can't go to {dest}."
        elif "take" in action_lower:
            for room, items in self._mock_objects.items():
                for item in items:
                    if item in action_lower and room == self._mock_location:
                        self._mock_inventory.append(item)
                        self._mock_objects[room].remove(item)
                        obs += f"You picked up the {item}."
                        break
            else:
                obs += "You can't take that."
        elif "clean" in action_lower:
            if "apple" in action_lower and "apple" in self._mock_inventory:
                obs += "You cleaned the apple."
                reward = 0.5
        elif "put" in action_lower and "fridge" in action_lower:
            if "apple" in self._mock_inventory and self._mock_location == "kitchen":
                obs += "You put the clean apple in the fridge. Task complete!"
                reward = 1.0
                done = True
        elif "look" in action_lower:
            items = ", ".join(self._mock_objects.get(self._mock_location, []))
            obs += f"You are in the {self._mock_location}. You see: {items}."
        elif "inventory" in action_lower:
            inv = ", ".join(self._mock_inventory) if self._mock_inventory else "nothing"
            obs += f"You are carrying: {inv}."
        else:
            obs += "Nothing happens."

        if self._mock_step >= self._max_steps:
            done = True

        self._update_gt_state_mock()
        self._admissible_commands = ["look", "inventory", "go to living_room", "go to bedroom", "go to kitchen"]

        return StepResult(observation=obs, reward=reward, done=done)

    def _update_gt_state_mock(self) -> None:
        objects = []
        for room, items in self._mock_objects.items():
            for item in items:
                objects.append({"name": item, "location": room, "attributes": []})
        for item in self._mock_inventory:
            objects.append({"name": item, "location": "inventory", "attributes": []})

        self._gt_state = {
            "objects": objects,
            "agent_location": self._mock_location,
            "hidden_variables": {},
            "goal_progress": {
                "has_apple": "apple" in self._mock_inventory,
                "apple_clean": False,  # simplified
                "in_fridge": False,
            },
        }

    def _update_gt_state(self, obs: str, info: dict) -> None:
        """Best-effort ground truth extraction from ALFWorld internals."""
        self._gt_state = {
            "objects": info.get("objects", []),
            "agent_location": info.get("location", "unknown"),
            "hidden_variables": {},
            "goal_progress": info.get("goal_progress", {}),
            "admissible_commands": self._admissible_commands,
        }

    @staticmethod
    def _extract_task(obs: str) -> str:
        """Pull the task description from the initial observation."""
        match = re.search(r"Your task is to:?\s*(.+?)(?:\n|$)", obs, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Fallback: first sentence
        return obs.split(".")[0].strip()
