"""Trace and compare belief states across all 3 agents on a single game."""

import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import textworld
from agents.llm_client import LLMClient
from agents.react_agent import ReActAgent
from agents.react_memory_agent import ReActMemoryAgent
from agents.two_agent_system import TwoAgentSystem
from scripts.quick_compare import NameMapper, extract_ground_truth, extract_task


def main():
    task_type = sys.argv[1] if len(sys.argv) > 1 else "look_at_obj"
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    data_path = os.path.expanduser("~/.cache/alfworld/json_2.1.1/valid_unseen")
    games = sorted(glob.glob(os.path.join(data_path, "**", "game.tw-pddl"), recursive=True))
    gf = None
    for g in games:
        if task_type and task_type not in g:
            continue
        with open(g) as f:
            data = json.load(f)
        if data.get("solvable"):
            gf = g
            break

    if not gf:
        print(f"No solvable game found for type={task_type}")
        return

    print(f"Game: {os.path.basename(os.path.dirname(os.path.dirname(gf)))}")

    llm = LLMClient(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        max_output_tokens=400,
        temperature=0.0,
    )

    agents_config = [
        ("ReAct", ReActAgent, {"history_window": 10}),
        ("ReAct+Mem", ReActMemoryAgent, {
            "history_window": 6, "memory_query_top_k": 5,
            "memory_max_entries": 50, "memory_max_tokens": 2000,
        }),
        ("TwoAgent", TwoAgentSystem, {"replan_interval": 1, "obs_window": 10}),
    ]

    for agent_name, AgentCls, cfg in agents_config:
        print("\n" + "=" * 70)
        print("  " + agent_name)
        print("=" * 70)

        ri = textworld.EnvInfos(won=True, admissible_commands=True, facts=True)
        env = textworld.start(gf, ri)
        gs = env.reset()
        mapper = NameMapper()
        obs = mapper.clean_text(gs.feedback)
        admissible = list(dict.fromkeys(
            [mapper.clean_action(a) for a in gs.admissible_commands]
        ))
        obs_with_cmds = obs + "\n\nAvailable actions: " + ", ".join(admissible)
        task = extract_task(obs)

        agent = AgentCls(llm, cfg)
        agent.reset(task, obs_with_cmds)

        for step in range(max_steps):
            result = agent.step(obs_with_cmds)
            raw_action = mapper.restore_action(result.action, gs.admissible_commands)
            gs_new, score, done = env.step(raw_action)

            obs = mapper.clean_text(gs_new.feedback)
            admissible = list(dict.fromkeys(
                [mapper.clean_action(a) for a in gs_new.admissible_commands]
            ))
            obs_with_cmds = obs + "\n\nAvailable actions: " + ", ".join(admissible)
            gs = gs_new
            won = getattr(gs_new, "won", False)

            print(f"\n  Step {step}")
            print(f"  Action: {result.action}")
            print(f"  Obs: {obs[:120]}")
            blen = len(result.belief_text)
            print(f"  Belief [{blen} chars]:")
            for line in result.belief_text[:600].split("\n"):
                print(f"    | {line}")
            if blen > 600:
                print(f"    | ... [{blen} total]")

            if done or won:
                status = "WON" if won else "DONE"
                print(f"  >>> {status} <<<")
                break

        env.close()
        budget = agent.get_budget_summary()
        print(f"\n  Budget: {budget}")


if __name__ == "__main__":
    main()
