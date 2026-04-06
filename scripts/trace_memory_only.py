"""Trace only ReAct+Memory agent, showing memory contents at each step."""

import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import textworld
from agents.llm_client import LLMClient
from agents.react_memory_agent import ReActMemoryAgent
from scripts.quick_compare import NameMapper, extract_task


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

    llm = LLMClient(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        max_output_tokens=400,
        temperature=0.0,
    )

    cfg = {
        "history_window": 6, "memory_query_top_k": 5,
        "memory_max_entries": 50, "memory_max_tokens": 2000,
    }

    ri = textworld.EnvInfos(won=True, admissible_commands=True, facts=True)
    env = textworld.start(gf, ri)
    gs = env.reset()
    mapper = NameMapper()
    obs = mapper.clean_text(gs.feedback)
    admissible = list(dict.fromkeys([mapper.clean_action(a) for a in gs.admissible_commands]))
    obs_with_cmds = obs + "\n\nAvailable actions: " + ", ".join(admissible)
    task = extract_task(obs)

    agent = ReActMemoryAgent(llm, cfg)
    agent.reset(task, obs_with_cmds)

    for step in range(max_steps):
        result = agent.step(obs_with_cmds)
        raw_action = mapper.restore_action(result.action, gs.admissible_commands)
        gs_new, score, done = env.step(raw_action)

        obs = mapper.clean_text(gs_new.feedback)
        admissible = list(dict.fromkeys([mapper.clean_action(a) for a in gs_new.admissible_commands]))
        obs_with_cmds = obs + "\n\nAvailable actions: " + ", ".join(admissible)
        gs = gs_new
        won = getattr(gs_new, "won", False)

        print(f"\n--- Step {step} ---")
        print(f"Action: {result.action}")
        print(f"Obs: {obs[:120]}")
        print(f"Thought: {result.thought}")
        print(f"Memory entries ({len(agent.memory.entries)}):")
        for e in agent.memory.entries:
            print(f"  [{e.entry_type.value}] {e.key}: {e.content}")

        if done or won:
            print(f">>> {'WON' if won else 'DONE'} <<<")
            break

    env.close()


if __name__ == "__main__":
    main()
