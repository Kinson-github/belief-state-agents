"""Analyze and visualize experiment results.

Usage:
    python scripts/analyze_results.py --results results/experiment_*.json
    python scripts/analyze_results.py --results results/ --plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_results(paths: list[str]) -> dict[str, Any]:
    """Load and merge result files."""
    merged = {}
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files = sorted(path.glob("*.json"))
        else:
            files = [path]
        for f in files:
            with open(f) as fh:
                data = json.load(fh)
                for agent, metrics in data.items():
                    if agent not in merged:
                        merged[agent] = metrics
                    # Could merge across runs here
    return merged


def print_comparison_table(results: dict[str, Any]) -> None:
    """Print a side-by-side comparison table."""
    agents = list(results.keys())
    if not agents:
        print("No results found.")
        return

    # Determine all metric keys
    all_keys = set()
    for metrics in results.values():
        all_keys.update(metrics.keys())
    all_keys = sorted(all_keys)

    # Header
    col_width = 20
    header = f"{'Metric':<30}" + "".join(f"{a:>{col_width}}" for a in agents)
    print(header)
    print("-" * len(header))

    for key in all_keys:
        row = f"{key:<30}"
        for agent in agents:
            val = results[agent].get(key, "N/A")
            if isinstance(val, float):
                row += f"{val:>{col_width}.4f}"
            else:
                row += f"{str(val):>{col_width}}"
        print(row)


def print_hypothesis_assessment(results: dict[str, Any]) -> None:
    """Assess the hypothesis based on results."""
    print("\n" + "=" * 60)
    print("HYPOTHESIS ASSESSMENT")
    print("=" * 60)

    agents = results.keys()
    if not ("react" in agents and "react_memory" in agents and "two_agent" in agents):
        print("Need all three agents (react, react_memory, two_agent) for assessment.")
        return

    r_a = results["react"]
    r_b = results["react_memory"]
    r_c = results["two_agent"]

    # 1. Does Architecture C beat A?
    gap_ca = r_c.get("success_rate", 0) - r_a.get("success_rate", 0)
    print(f"\n1. Two-Agent vs ReAct success gap: {gap_ca:+.4f}")
    if gap_ca > 0.05:
        print("   -> Two-agent system outperforms ReAct baseline.")
    else:
        print("   -> No significant advantage for two-agent system.")

    # 2. Does Architecture B recover the gap?
    gap_ba = r_b.get("success_rate", 0) - r_a.get("success_rate", 0)
    gap_cb = r_c.get("success_rate", 0) - r_b.get("success_rate", 0)
    if gap_ca > 0.05:
        recovery = gap_ba / gap_ca if gap_ca != 0 else 0
        print(f"\n2. ReAct+Memory recovers {recovery:.0%} of the gap")
        print(f"   A->B gap: {gap_ba:+.4f},  B->C gap: {gap_cb:+.4f}")
        if recovery > 0.7:
            print("   -> SUPPORTS HYPOTHESIS: memory alone recovers most of the gain.")
        elif recovery > 0.3:
            print("   -> PARTIAL SUPPORT: memory helps, but role specialization adds value.")
        else:
            print("   -> AGAINST HYPOTHESIS: role specialization matters more than memory.")

    # 3. Belief quality comparison
    belief_a = r_a.get("mean_belief_world_f1", 0)
    belief_b = r_b.get("mean_belief_world_f1", 0)
    belief_c = r_c.get("mean_belief_world_f1", 0)
    print(f"\n3. Belief quality (world-state F1):")
    print(f"   ReAct:          {belief_a:.4f}")
    print(f"   ReAct+Memory:   {belief_b:.4f}")
    print(f"   Two-Agent:      {belief_c:.4f}")
    if belief_b > 0 and belief_c > 0:
        if abs(belief_b - belief_c) < 0.05 and gap_cb > 0.05:
            print("   -> Belief quality is similar but C still wins => role specialization helps!")
        elif belief_c > belief_b + 0.05:
            print("   -> C has better beliefs => gains may come from better belief construction")

    # 4. Budget fairness
    tokens_a = r_a.get("mean_input_tokens", 0) + r_a.get("mean_output_tokens", 0)
    tokens_b = r_b.get("mean_input_tokens", 0) + r_b.get("mean_output_tokens", 0)
    tokens_c = r_c.get("mean_input_tokens", 0) + r_c.get("mean_output_tokens", 0)
    print(f"\n4. Token budget (mean per episode):")
    print(f"   ReAct:          {tokens_a:.0f}")
    print(f"   ReAct+Memory:   {tokens_b:.0f}")
    print(f"   Two-Agent:      {tokens_c:.0f}")
    max_tokens = max(tokens_a, tokens_b, tokens_c)
    min_tokens = min(t for t in [tokens_a, tokens_b, tokens_c] if t > 0) if any([tokens_a, tokens_b, tokens_c]) else 1
    if max_tokens / max(min_tokens, 1) > 1.5:
        print("   WARNING: Budget imbalance > 1.5x. Results may not be fairly comparable.")


def plot_results(results: dict[str, Any], output_dir: str = "results") -> None:
    """Generate comparison plots."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed. Skipping plots.")
        return

    agents = list(results.keys())
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Bar chart: success rate + belief metrics
    metrics_to_plot = [
        ("success_rate", "Success Rate"),
        ("mean_belief_world_f1", "Belief World-State F1"),
        ("mean_belief_subgoal_acc", "Subgoal Prediction Acc"),
        ("mean_reward", "Mean Cumulative Reward"),
    ]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(4 * len(metrics_to_plot), 5))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    colors = {"react": "#4C72B0", "react_memory": "#55A868", "two_agent": "#C44E52"}
    agent_labels = {"react": "ReAct", "react_memory": "ReAct+Mem", "two_agent": "Two-Agent"}

    for ax, (metric_key, title) in zip(axes, metrics_to_plot):
        values = [results[a].get(metric_key, 0) for a in agents]
        bars = ax.bar(
            [agent_labels.get(a, a) for a in agents],
            values,
            color=[colors.get(a, "#999999") for a in agents],
        )
        ax.set_title(title)
        ax.set_ylim(0, max(max(values) * 1.2, 0.01))
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plot_path = Path(output_dir) / "comparison.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Plot saved to {plot_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analyze experiment results")
    parser.add_argument("--results", nargs="+", required=True, help="Result JSON files or directory")
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    args = parser.parse_args()

    results = load_results(args.results)
    print_comparison_table(results)
    print_hypothesis_assessment(results)

    if args.plot:
        plot_results(results)


if __name__ == "__main__":
    main()
