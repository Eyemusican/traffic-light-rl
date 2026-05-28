"""
Results Comparison — DQN vs Fixed-Time Traffic Light
DAM303 Deep Reinforcement Learning — Final Project

Reads:
  training_log.csv      — produced by train_dqn.py
  baseline_results.txt  — produced by run_baseline.py

Outputs:
  comparison_plot.png   — side-by-side bar chart + DQN learning curve
  results_summary.txt   — plain-text summary with percentage improvement
"""

import csv
import os
import sys

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:
    print("ERROR: matplotlib not installed.  Run:  pip install matplotlib")
    sys.exit(1)


# ── Readers ───────────────────────────────────────────────────────────────────

def read_training_log(path: str = "training_log.csv"):
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.  Run train_dqn.py first.")
        sys.exit(1)
    episodes, rewards, epsilons, waiting_times = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            epsilons.append(float(row["epsilon"]))
            waiting_times.append(float(row["avg_waiting_time"]))
    return episodes, rewards, epsilons, waiting_times


def read_baseline(path: str = "baseline_results.txt") -> float:
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.  Run run_baseline.py first.")
        sys.exit(1)
    with open(path) as f:
        for line in f:
            if line.startswith("Average waiting time:"):
                return float(line.split(":")[1].strip().rstrip("s"))
    raise ValueError(f"Could not parse 'Average waiting time' from {path}")


def smooth(values: list[float], window: int = 5) -> list[float]:
    return [
        float(np.mean(values[max(0, i - window + 1): i + 1]))
        for i in range(len(values))
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    episodes, rewards, epsilons, dqn_waiting = read_training_log()
    baseline_avg = read_baseline()

    # Use the last 10 episodes as DQN's converged performance
    last_n = min(10, len(dqn_waiting))
    dqn_avg = float(np.mean(dqn_waiting[-last_n:]))

    improvement = (
        (baseline_avg - dqn_avg) / baseline_avg * 100
        if baseline_avg > 0 else 0.0
    )

    print(f"Fixed-Time avg wait (baseline)        : {baseline_avg:.4f}s")
    print(f"DQN avg wait (last {last_n} episodes)  : {dqn_avg:.4f}s")
    print(f"Percentage improvement                 : {improvement:+.2f}%")

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Traffic Light Control: DQN vs Fixed-Time\nThimphu Intersection — DAM303 Project",
        fontsize=13, fontweight="bold"
    )

    # Left: bar chart
    ax = axes[0]
    colors = ["#e74c3c", "#2ecc71"]
    bars = ax.bar(
        ["Fixed-Time", f"DQN\n(last {last_n} eps)"],
        [baseline_avg, dqn_avg],
        color=colors,
        width=0.45,
        edgecolor="black",
        linewidth=0.8,
    )
    ax.bar_label(bars, fmt="%.3fs", padding=4, fontsize=11, fontweight="bold")

    direction = "▼" if dqn_avg < baseline_avg else "▲"
    ax.set_title(
        f"Average Vehicle Waiting Time\n{direction} {abs(improvement):.1f}% {'improvement' if improvement > 0 else 'regression'}",
        fontsize=11,
    )
    ax.set_ylabel("Average Waiting Time (s)")
    ax.set_ylim(0, max(baseline_avg, dqn_avg) * 1.3)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: DQN learning curve vs baseline
    ax = axes[1]
    ax.plot(episodes, dqn_waiting, alpha=0.3, color="steelblue")
    ax.plot(episodes, smooth(dqn_waiting), color="steelblue", lw=2, label="DQN (smoothed)")
    ax.axhline(
        y=baseline_avg, color="#e74c3c",
        linestyle="--", lw=1.8, label=f"Fixed-Time = {baseline_avg:.3f}s"
    )
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Avg Waiting Time (s)")
    ax.set_title("DQN Learning Progress vs Fixed-Time Baseline", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("comparison_plot.png", dpi=150)
    print("Comparison plot saved → comparison_plot.png")
    plt.close()

    # ── Summary text ──────────────────────────────────────────────────────────
    with open("results_summary.txt", "w") as f:
        sep = "=" * 50
        f.write(f"Traffic Light Control — Results Summary\n{sep}\n\n")
        f.write(f"Project     : DAM303 Deep Reinforcement Learning\n")
        f.write(f"Intersection: Thimphu custom plus-shaped network\n\n")
        f.write(f"{sep}\n")
        f.write(f"FIXED-TIME SIGNAL (baseline)\n")
        f.write(f"  Avg waiting time  : {baseline_avg:.4f} s\n")
        f.write(f"  Signal plan       : 42s green + 3s yellow per approach\n\n")
        f.write(f"DQN AGENT\n")
        f.write(f"  Training episodes : {len(episodes)}\n")
        f.write(f"  Avg waiting time  : {dqn_avg:.4f} s  (last {last_n} episodes)\n")
        f.write(f"  Final epsilon     : {epsilons[-1]:.6f}\n\n")
        f.write(f"{sep}\n")
        sign = "improvement" if improvement > 0 else "regression"
        f.write(f"PERCENTAGE {sign.upper():12s}: {improvement:+.2f}%\n")
        f.write(f"{sep}\n\n")
        if improvement > 0:
            f.write(
                f"The DQN agent reduced average vehicle waiting time by "
                f"{improvement:.1f}% compared to the fixed-time baseline.\n"
            )
        else:
            f.write(
                f"The DQN agent did not outperform the fixed-time baseline "
                f"({abs(improvement):.1f}% worse). More training episodes or "
                f"hyper-parameter tuning may be needed.\n"
            )

    print("Summary saved → results_summary.txt")


if __name__ == "__main__":
    main()
