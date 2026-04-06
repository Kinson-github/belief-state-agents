"""Quick 3-agent comparison on ALFWorld.

Uses textworld directly (no gym). Cleans ALFWorld's coordinate-laden
object names into human-readable form and provides admissible commands.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import textworld

from agents.llm_client import LLMClient
from agents.react_agent import ReActAgent
from agents.react_memory_agent import ReActMemoryAgent
from agents.two_agent_system import TwoAgentSystem
from evaluation.belief_probes import BeliefProbe


# ------------------------------------------------------------------
# Name mapping: coordinate names -> human-readable names
# ------------------------------------------------------------------
class NameMapper:
    """Maps ALFWorld coordinate object names to short readable names.

    e.g. 'desk_bar__minus_01_dot_58_bar__plus_00_dot_02_bar__plus_00_dot_67'
      -> 'desk 1'
    """

    def __init__(self):
        self._raw_to_clean: dict[str, str] = {}
        self._clean_to_raw: dict[str, str] = {}
        self._type_counters: dict[str, int] = collections.defaultdict(int)

    def get_clean_name(self, raw: str) -> str:
        if raw in self._raw_to_clean:
            return self._raw_to_clean[raw]

        # Extract base type: everything before '_bar_'
        base = raw.split("_bar_")[0] if "_bar_" in raw else raw
        self._type_counters[base] += 1
        clean = f"{base} {self._type_counters[base]}"
        self._raw_to_clean[raw] = clean
        self._clean_to_raw[clean] = raw
        return clean

    def clean_text(self, text: str) -> str:
        """Replace all coordinate names in text with clean names."""
        # Find all coordinate-style names
        pattern = r'\b(\w+?)(_bar__[a-z]+_\d+_dot_\d+)+'
        def _replace(m):
            return self.get_clean_name(m.group(0))
        return re.sub(pattern, _replace, text)

    def clean_action(self, action: str) -> str:
        """Clean an admissible command for display to agent."""
        return self.clean_text(action)

    def restore_action(self, clean_action: str, raw_admissible: list[str] | None = None) -> str:
        """Map agent's clean action back to raw ALFWorld action.

        First tries substituting clean names back to raw. If raw_admissible
        is provided, also tries best-match against the admissible list.
        """
        # Substitute clean names -> raw names
        restored = clean_action
        # Sort by length descending to avoid partial replacements
        for clean, raw in sorted(self._clean_to_raw.items(), key=lambda x: -len(x[0])):
            restored = restored.replace(clean, raw)

        # If we have admissible commands, find the best match
        if raw_admissible:
            # Exact match after restoration
            if restored in raw_admissible:
                return restored
            # Try matching cleaned versions
            clean_to_raw_cmd = {self.clean_text(cmd): cmd for cmd in raw_admissible}
            if clean_action in clean_to_raw_cmd:
                return clean_to_raw_cmd[clean_action]
            # Fuzzy: find command with most word overlap
            action_words = set(clean_action.lower().split())
            best_score, best_cmd = -1, raw_admissible[0]
            for raw_cmd in raw_admissible:
                clean_cmd = self.clean_text(raw_cmd)
                cmd_words = set(clean_cmd.lower().split())
                overlap = len(action_words & cmd_words)
                if overlap > best_score:
                    best_score = overlap
                    best_cmd = raw_cmd
            return best_cmd

        return restored


def extract_ground_truth(game_state, mapper: NameMapper) -> dict:
    """Extract structured ground truth from textworld facts."""
    objects = []
    agent_location = "unknown"
    inventory_items = []

    # Build location lookup: raw_loc -> receptacle name
    loc_to_receptacle: dict[str, str] = {}
    for fact in game_state.facts:
        if fact.name == "receptacleatlocation":
            recep_raw = fact.arguments[0].name
            loc_raw = fact.arguments[1].name
            loc_to_receptacle[loc_raw] = mapper.get_clean_name(recep_raw)

    for fact in game_state.facts:
        if fact.name == "inreceptacle":
            obj_raw = fact.arguments[0].name
            recep_raw = fact.arguments[1].name
            obj_clean = mapper.get_clean_name(obj_raw)
            recep_clean = mapper.get_clean_name(recep_raw)
            obj_base = obj_raw.split("_bar_")[0] if "_bar_" in obj_raw else obj_raw
            objects.append({
                "name": obj_base,
                "location": recep_clean,
                "attributes": [],
            })
        elif fact.name == "atlocation" and "agent" in fact.arguments[0].name:
            loc_raw = fact.arguments[1].name
            agent_location = loc_to_receptacle.get(loc_raw, loc_raw)
        elif fact.name == "holds":
            obj_raw = fact.arguments[1].name
            obj_base = obj_raw.split("_bar_")[0] if "_bar_" in obj_raw else obj_raw
            inventory_items.append(obj_base)

    return {
        "objects": objects,
        "agent_location": agent_location,
        "hidden_variables": {},
        "inventory": inventory_items,
    }


def find_game_files(data_path: str, max_games: int = 3, task_type: str = "") -> list[str]:
    games = sorted(glob.glob(
        os.path.join(data_path, "**", "game.tw-pddl"), recursive=True
    ))
    solvable = []
    for g in games:
        if task_type and task_type not in g:
            continue
        with open(g) as f:
            data = json.load(f)
        if data.get("solvable", False):
            solvable.append(g)
        if len(solvable) >= max_games:
            break
    return solvable


def extract_task(obs: str) -> str:
    """Pull task from ALFWorld initial observation."""
    match = re.search(r"Your task is to:?\s*(.+?)(?:\n|$)", obs, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Fallback: last line often has the task
    lines = [l.strip() for l in obs.strip().split("\n") if l.strip()]
    return lines[-1] if lines else obs[:200]


def play_game(game_file: str, agent, max_steps: int = 25) -> dict:
    """Play a single game with an agent."""
    request_infos = textworld.EnvInfos(
        won=True,
        admissible_commands=True,
        facts=True,
    )
    env = textworld.start(game_file, request_infos)
    gs = env.reset()

    mapper = NameMapper()

    # Clean initial observation
    raw_obs = gs.feedback
    obs = mapper.clean_text(raw_obs)
    admissible = [mapper.clean_action(a) for a in gs.admissible_commands]

    task = extract_task(obs)

    # Inject admissible commands into initial obs
    admissible = list(dict.fromkeys(admissible))  # deduplicate
    obs_with_cmds = f"{obs}\n\nAvailable actions: {', '.join(admissible)}"

    agent.reset(task, obs_with_cmds)
    probe = BeliefProbe()

    total_reward = 0.0
    steps_data = []
    gs_new_prev_raw = gs.admissible_commands  # for first step

    for step_idx in range(max_steps):
        # Give agent current obs (with admissible commands)
        result = agent.step(obs_with_cmds if step_idx > 0 else obs_with_cmds)

        # Map agent's action back to raw ALFWorld format
        raw_admissible = gs.admissible_commands if step_idx == 0 else gs_new_prev_raw
        raw_action = mapper.restore_action(result.action, raw_admissible)

        # Step environment
        gs_new, score, done = env.step(raw_action)
        gs_new_prev_raw = gs_new.admissible_commands  # save for next step

        raw_obs = gs_new.feedback
        obs = mapper.clean_text(raw_obs)
        admissible = [mapper.clean_action(a) for a in gs_new.admissible_commands]
                # Deduplicate admissible (different raw coords may map to same clean name)
        admissible = list(dict.fromkeys(admissible))
        obs_with_cmds = f"{obs}\n\nAvailable actions: {', '.join(admissible)}"

        reward = float(score)
        total_reward += reward
        won = gs_new.won if hasattr(gs_new, 'won') else False

        # Belief probe with real ground truth from textworld facts
        gt_state = extract_ground_truth(gs_new, mapper)
        f1 = probe.world_state_f1(result.belief_text, gt_state)

        steps_data.append({
            "step": step_idx,
            "action_clean": result.action,
            "action_raw": raw_action,
            "reward": reward,
            "belief_f1": f1,
            "in_tokens": result.input_tokens,
            "out_tokens": result.output_tokens,
        })

        status = "WON!" if won else ""
        print(f"    Step {step_idx:2d} | {result.action:<45s} | R={reward:.0f} {status}")

        if done or won:
            break

    env.close()
    budget = agent.get_budget_summary()

    return {
        "won": total_reward > 0 or (hasattr(gs_new, 'won') and gs_new.won),
        "total_reward": total_reward,
        "steps_taken": len(steps_data),
        "total_input_tokens": budget["total_input_tokens"],
        "total_output_tokens": budget["total_output_tokens"],
        "total_llm_calls": budget["total_llm_calls"],
        "mean_belief_f1": sum(s["belief_f1"] for s in steps_data) / len(steps_data) if steps_data else 0,
    }


def main():
    data_path = os.path.expanduser("~/.cache/alfworld/json_2.1.1/valid_unseen")
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 25

    task_type = sys.argv[3] if len(sys.argv) > 3 else "pick_and_place"
    print(f"Finding {n_games} solvable games (type={task_type or 'any'})...")
    game_files = find_game_files(data_path, max_games=n_games, task_type=task_type)
    print(f"Found {len(game_files)} games\n")

    llm = LLMClient(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        max_output_tokens=200,
        temperature=0.0,
    )

    agents_config = [
        ("ReAct", ReActAgent, {"history_window": 10}),
        ("ReAct+Memory", ReActMemoryAgent, {
            "history_window": 6,
            "memory_query_top_k": 5,
            "memory_max_entries": 50,
            "memory_max_tokens": 2000,
        }),
        ("TwoAgent", TwoAgentSystem, {
            "replan_interval": 1,
            "obs_window": 10,
        }),
    ]

    all_results: dict[str, list[dict]] = {}

    for agent_name, AgentCls, cfg in agents_config:
        print(f"\n{'='*60}")
        print(f"  {agent_name}")
        print(f"{'='*60}")

        results = []
        for i, gf in enumerate(game_files):
            game_dir = os.path.basename(os.path.dirname(gf))
            print(f"\n  Game {i+1}/{len(game_files)}: {game_dir}")
            agent = AgentCls(llm, cfg)
            t0 = time.time()
            result = play_game(gf, agent, max_steps=max_steps)
            elapsed = time.time() - t0
            status = "WIN" if result["won"] else "FAIL"
            print(f"  -> {status} | steps={result['steps_taken']} | "
                  f"tokens={result['total_input_tokens']}+{result['total_output_tokens']} | "
                  f"belief_f1={result['mean_belief_f1']:.3f} | {elapsed:.1f}s")
            results.append(result)

        all_results[agent_name] = results

    # Summary
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"{'Agent':<15} {'Win%':>6} {'Steps':>6} {'Tokens':>8} {'LLM':>5} {'Belief':>7}")
    print("-" * 50)

    for agent_name, results in all_results.items():
        n = len(results)
        wins = sum(1 for r in results if r["won"])
        avg_steps = sum(r["steps_taken"] for r in results) / n
        avg_tokens = sum(r["total_input_tokens"] + r["total_output_tokens"] for r in results) / n
        avg_calls = sum(r["total_llm_calls"] for r in results) / n
        avg_f1 = sum(r["mean_belief_f1"] for r in results) / n
        print(f"{agent_name:<15} {wins/n:>5.0%} {avg_steps:>6.1f} {avg_tokens:>8.0f} {avg_calls:>5.0f} {avg_f1:>7.3f}")

    # Save
    output_path = "results/quick_compare.json"
    Path("results").mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
