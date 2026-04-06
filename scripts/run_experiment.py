"""Main experiment runner.

Usage:
    python scripts/run_experiment.py --config configs/alfworld.yaml
    python scripts/run_experiment.py --config configs/alfworld.yaml --agent react
    python scripts/run_experiment.py --config configs/alfworld.yaml --agent all --episodes 10
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.llm_client import LLMClient
from agents.react_agent import ReActAgent
from agents.react_memory_agent import ReActMemoryAgent
from agents.two_agent_system import TwoAgentSystem
from agents.base import AgentBase
from envs.alfworld_wrapper import ALFWorldEnv
from envs.scienceworld_wrapper import ScienceWorldEnv
from envs.base import EnvBase
from evaluation.metrics import EpisodeMetrics, aggregate_metrics
from evaluation.belief_probes import BeliefProbe
from evaluation.budget_tracker import BudgetTracker, compare_budgets


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def create_env(config: dict) -> EnvBase:
    env_name = config["environment"]["name"]
    if env_name == "alfworld":
        return ALFWorldEnv(config["environment"])
    elif env_name == "scienceworld":
        return ScienceWorldEnv(config["environment"])
    else:
        raise ValueError(f"Unknown environment: {env_name}")


def create_agent(agent_type: str, llm: LLMClient, config: dict) -> AgentBase:
    agent_configs = config["agents"]
    if agent_type == "react":
        return ReActAgent(llm, agent_configs.get("react", {}))
    elif agent_type == "react_memory":
        return ReActMemoryAgent(llm, agent_configs.get("react_memory", {}))
    elif agent_type == "two_agent":
        return TwoAgentSystem(llm, agent_configs.get("two_agent", {}))
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def run_episode(
    agent: AgentBase,
    env: EnvBase,
    belief_probe: BeliefProbe | None = None,
    task_id: str | None = None,
) -> EpisodeMetrics:
    """Run a single episode and collect metrics."""
    metrics = EpisodeMetrics(
        env_name=env.name,
        agent_name=agent.name,
        task_id=task_id or "",
        max_steps=env.max_steps,
    )
    tracker = BudgetTracker(agent_name=agent.name)

    # Reset
    initial_obs = env.reset(task_id)
    agent.reset(env.task_description, initial_obs)

    obs = initial_obs
    done = False

    for step_idx in range(env.max_steps):
        if done:
            break

        # Agent acts
        agent_result = agent.step(obs)

        # Track budget
        tracker.record_step(
            input_tokens=agent_result.input_tokens,
            output_tokens=agent_result.output_tokens,
            llm_calls=agent_result.llm_calls,
        )

        # Environment steps
        env_result = env.step(agent_result.action)
        obs = env_result.observation
        done = env_result.done
        metrics.cumulative_reward += env_result.reward
        metrics.steps_taken = step_idx + 1

        # --- Belief probes (every step or every N steps) ---
        if belief_probe and agent_result.belief_text:
            gt_state = env.get_ground_truth_state()

            # Probe 1: World-state F1
            f1 = belief_probe.world_state_f1(agent_result.belief_text, gt_state)
            metrics.belief_world_state_f1.append(f1)

            # Probe 2: Subgoal prediction
            optimal_actions = env.get_optimal_next_actions(k=3)
            subgoal_acc = belief_probe.subgoal_prediction_accuracy(
                agent_result.belief_text, optimal_actions
            )
            metrics.belief_subgoal_accuracy.append(subgoal_acc)

            # Probe 3: Hidden variable inference
            hidden_vars = gt_state.get("hidden_variables", {})
            if hidden_vars:
                hidden_acc = belief_probe.hidden_variable_accuracy(
                    agent_result.belief_text, hidden_vars
                )
                metrics.belief_hidden_var_accuracy.append(hidden_acc)

        # Record step detail
        metrics.step_details.append({
            "step": step_idx,
            "action": agent_result.action,
            "thought": agent_result.thought,
            "observation": obs,
            "reward": env_result.reward,
            "done": done,
            "input_tokens": agent_result.input_tokens,
            "output_tokens": agent_result.output_tokens,
        })

    # Final metrics
    metrics.success = metrics.cumulative_reward > 0 and done
    budget = agent.get_budget_summary()
    metrics.total_input_tokens = budget["total_input_tokens"]
    metrics.total_output_tokens = budget["total_output_tokens"]
    metrics.total_llm_calls = budget["total_llm_calls"]

    return metrics


def run_experiment(config: dict, agent_types: list[str], n_episodes: int) -> dict:
    """Run full experiment: all agents × N episodes."""
    # Create LLM client
    llm = LLMClient(
        provider=config["llm"]["provider"],
        model=config["llm"]["model"],
        temperature=config["llm"].get("temperature", 0.0),
        max_output_tokens=config["llm"].get("max_output_tokens", 512),
    )

    # Create judge LLM for belief probes
    eval_config = config.get("evaluation", {})
    belief_probe = None
    if eval_config.get("use_judge_llm", False):
        judge_llm = LLMClient(
            provider=config["llm"]["provider"],
            model=eval_config.get("judge_model", "gpt-4o-mini"),
            temperature=0.0,
            max_output_tokens=200,
        )
        belief_probe = BeliefProbe(judge_llm)
    else:
        belief_probe = BeliefProbe()  # keyword-based probes only

    # Run
    all_results: dict[str, list[EpisodeMetrics]] = {}

    for agent_type in agent_types:
        print(f"\n{'='*60}")
        print(f"Running agent: {agent_type}")
        print(f"{'='*60}")

        env = create_env(config)
        agent = create_agent(agent_type, llm, config)
        episodes: list[EpisodeMetrics] = []

        for ep_idx in range(n_episodes):
            t0 = time.time()
            metrics = run_episode(
                agent=agent,
                env=env,
                belief_probe=belief_probe,
                task_id=f"task_{ep_idx}",
            )
            elapsed = time.time() - t0

            episodes.append(metrics)
            status = "SUCCESS" if metrics.success else "FAIL"
            print(
                f"  Episode {ep_idx+1}/{n_episodes}: {status} | "
                f"reward={metrics.cumulative_reward:.2f} | "
                f"steps={metrics.steps_taken} | "
                f"tokens={metrics.total_input_tokens+metrics.total_output_tokens} | "
                f"{elapsed:.1f}s"
            )

        all_results[agent_type] = episodes

    # Aggregate and report
    print(f"\n{'='*60}")
    print("AGGREGATE RESULTS")
    print(f"{'='*60}")

    report = {}
    for agent_type, episodes in all_results.items():
        agg = aggregate_metrics(episodes)
        report[agent_type] = agg
        print(f"\n--- {agent_type} ---")
        for k, v in agg.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Run belief-state experiment")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--agent",
        default="all",
        choices=["react", "react_memory", "two_agent", "all"],
        help="Which agent(s) to run",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override n_episodes")
    parser.add_argument("--output", default=None, help="Path to save results JSON")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.agent == "all":
        agent_types = ["react", "react_memory", "two_agent"]
    else:
        agent_types = [args.agent]

    n_episodes = args.episodes or config.get("evaluation", {}).get("n_episodes", 10)

    report = run_experiment(config, agent_types, n_episodes)

    # Save results
    output_path = args.output or f"results/experiment_{int(time.time())}.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
