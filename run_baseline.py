"""
Fixed-Time Traffic Light Baseline — Thimphu Intersection
DAM303 Deep Reinforcement Learning — Final Project

Uses sumo-rl with fixed_ts=True so SUMO runs its programmed static signal
plan (42s south-green / 3s yellow / 42s west-green / 3s yellow) without any
RL intervention.  Collects system_mean_waiting_time over 10 episodes.

Output:  baseline_results.txt
"""

import os
import sys

import numpy as np

# ── Dependency checks ─────────────────────────────────────────────────────────
try:
    import sumo_rl
except ImportError:
    print("ERROR: sumo-rl not installed.  Run:  pip install sumo-rl")
    sys.exit(1)

# ── Configuration ─────────────────────────────────────────────────────────────
NET_FILE    = "thimphu.net.xml"
ROUTE_FILE  = "thimphu_new.rou.xml"
NUM_EPISODES   = 10
NUM_SECONDS    = 1000
DELTA_TIME     = 5


def run_fixed_episode() -> tuple[float, int]:
    """
    Run one episode with fixed-time signals.
    Returns (avg_waiting_time, num_steps).
    """
    env = sumo_rl.SumoEnvironment(
        net_file         = NET_FILE,
        route_file       = ROUTE_FILE,
        use_gui          = False,
        num_seconds      = NUM_SECONDS,
        single_agent     = True,
        delta_time       = DELTA_TIME,
        fixed_ts         = True,      # ← SUMO uses its static tlLogic, no RL control
        sumo_warnings    = False,
        time_to_teleport = -1,
    )

    obs, _ = env.reset()
    total_waiting = 0.0
    steps         = 0
    terminated    = False
    truncated     = False

    while not (terminated or truncated):
        # With fixed_ts=True the action is ignored; we pass 0 as a placeholder
        obs, reward, terminated, truncated, info = env.step(0)
        total_waiting += float(info.get("system_mean_waiting_time", 0.0))
        steps         += 1

    env.close()

    avg_wait = total_waiting / steps if steps > 0 else 0.0
    return avg_wait, steps


def main():
    if not os.path.exists(NET_FILE):
        print(f"ERROR: {NET_FILE} not found.")
        sys.exit(1)
    if not os.path.exists(ROUTE_FILE):
        print(f"ERROR: {ROUTE_FILE} not found.")
        sys.exit(1)

    print("=" * 55)
    print(" Fixed-Time Baseline Evaluation")
    print(f" Episodes : {NUM_EPISODES}  |  Sim time : {NUM_SECONDS}s")
    print(" Signal plan: 42s green / 3s yellow (each approach)")
    print("=" * 55)

    waiting_per_ep: list[float] = []

    for ep in range(1, NUM_EPISODES + 1):
        print(f"  Episode {ep:2d}/{NUM_EPISODES} ...", end=" ", flush=True)
        avg_wait, steps = run_fixed_episode()
        waiting_per_ep.append(avg_wait)
        print(f"avg wait = {avg_wait:.4f}s  ({steps} steps)")

    overall_avg = float(np.mean(waiting_per_ep))
    overall_std = float(np.std(waiting_per_ep))

    print()
    print(f"  Overall average : {overall_avg:.4f}s  (±{overall_std:.4f}s)")

    # ── Save results ──────────────────────────────────────────────────────────
    with open("baseline_results.txt", "w") as f:
        f.write("Fixed-Time Traffic Light Baseline\n")
        f.write("=" * 40 + "\n")
        f.write(f"Net file       : {NET_FILE}\n")
        f.write(f"Route file     : {ROUTE_FILE}\n")
        f.write(f"Episodes       : {NUM_EPISODES}\n")
        f.write(f"Sim seconds    : {NUM_SECONDS}\n")
        f.write(f"Step size      : {DELTA_TIME}s\n")
        f.write(f"Signal plan    : 42s green + 3s yellow per approach\n")
        f.write("\nPer-episode results:\n")
        for i, wt in enumerate(waiting_per_ep, 1):
            f.write(f"  Episode {i:2d}: {wt:.6f}s\n")
        f.write(f"\nAverage waiting time: {overall_avg:.6f}s\n")
        f.write(f"Std deviation       : {overall_std:.6f}s\n")

    print("Baseline results saved → baseline_results.txt")


if __name__ == "__main__":
    main()
