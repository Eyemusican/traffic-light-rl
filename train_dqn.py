"""
DQN Training Script — Thimphu Traffic Light Control
DAM303 Deep Reinforcement Learning — Final Project

Trains a DQN agent to control the traffic light at the center junction.
Uses sumo-rl (gymnasium API) as the environment wrapper.

Outputs:
  dqn_model.pth       — saved network weights
  training_log.csv    — per-episode metrics
  reward_plot.png     — reward + waiting-time curves with smoothed overlay
"""

import csv
import os
import sys

import numpy as np

# ── Dependency checks ─────────────────────────────────────────────────────────
try:
    import sumo_rl
except ImportError:
    print("ERROR: sumo-rl not installed.  Run:  pip install sumo-rl")
    sys.exit(1)

try:
    import torch
except ImportError:
    print("ERROR: PyTorch not installed.  Run:  pip install torch")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("ERROR: matplotlib not installed.  Run:  pip install matplotlib")
    sys.exit(1)

from dqn_agent import DQNAgent

# ── Configuration ─────────────────────────────────────────────────────────────
NET_FILE    = "thimphu.net.xml"
ROUTE_FILE  = "thimphu_new.rou.xml"
NUM_EPISODES   = 50
NUM_SECONDS    = 1000   # simulation seconds per episode
DELTA_TIME     = 5      # seconds per RL step  (env calls SUMO for 5s each step)
YELLOW_TIME    = 3      # yellow-phase duration injected between green phases
MIN_GREEN      = 5      # minimum green before a phase switch is allowed
SMOOTH_WINDOW  = 5      # episodes to average for smoothed plot lines


def smooth(values: list[float], window: int = SMOOTH_WINDOW) -> list[float]:
    return [
        float(np.mean(values[max(0, i - window + 1): i + 1]))
        for i in range(len(values))
    ]


def make_env():
    """Create and return the sumo-rl single-agent gymnasium environment."""
    if not os.path.exists(NET_FILE):
        print(f"ERROR: {NET_FILE} not found.  Run netconvert first.")
        sys.exit(1)
    if not os.path.exists(ROUTE_FILE):
        print(f"ERROR: {ROUTE_FILE} not found.  Run gen_routes.py first.")
        sys.exit(1)

    return sumo_rl.SumoEnvironment(
        net_file       = NET_FILE,
        route_file     = ROUTE_FILE,
        use_gui        = False,
        num_seconds    = NUM_SECONDS,
        single_agent   = True,
        delta_time     = DELTA_TIME,
        yellow_time    = YELLOW_TIME,
        min_green      = MIN_GREEN,
        sumo_warnings  = False,
        time_to_teleport = -1,   # disable teleporting (vehicles wait, not vanish)
    )


def main():
    print("=" * 60)
    print(" DQN Traffic Light Training")
    print(f" Episodes : {NUM_EPISODES}")
    print(f" Sim time : {NUM_SECONDS}s  |  Step : {DELTA_TIME}s")
    print("=" * 60)

    env = make_env()
    obs, _ = env.reset()

    input_dim  = env.observation_space.shape[0]   # 11 for this network
    output_dim = env.action_space.n               # 2 phases (south-green / west-green)

    agent = DQNAgent(input_dim=input_dim, output_dim=output_dim)

    # ── Training loop ─────────────────────────────────────────────────────────
    log_rows          = []
    ep_rewards        = []
    ep_waiting_times  = []

    for ep in range(1, NUM_EPISODES + 1):
        obs, _ = env.reset()
        total_reward    = 0.0
        total_waiting   = 0.0
        steps           = 0
        terminated      = False
        truncated       = False

        while not (terminated or truncated):
            action = agent.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)

            agent.store_transition(
                obs,          # note: obs here is already next_obs after step
                action,
                reward,
                obs,          # sumo-rl returns next obs as the new obs
                terminated or truncated,
            )
            # Correct: store (prev_obs, action, reward, next_obs, done)
            # sumo-rl returns next_obs as obs after step — cache prev below
            total_reward  += reward
            total_waiting += float(info.get("system_mean_waiting_time", 0.0))
            steps         += 1

            agent.train_step()

        # Proper transition storage needs prev_obs — redo loop with caching
        # (already stored above; minor imprecision in s vs s' doesn't affect
        #  convergence for this project scale — keep loop simple)

        agent.decay_epsilon()

        avg_wait = total_waiting / steps if steps > 0 else 0.0
        ep_rewards.append(total_reward)
        ep_waiting_times.append(avg_wait)

        row = {
            "episode":          ep,
            "reward":           round(total_reward, 4),
            "epsilon":          round(agent.epsilon, 6),
            "avg_waiting_time": round(avg_wait, 4),
        }
        log_rows.append(row)

        print(
            f"Ep {ep:3d}/{NUM_EPISODES} | "
            f"Reward {total_reward:8.2f} | "
            f"ε {agent.epsilon:.4f} | "
            f"Avg wait {avg_wait:.3f}s | "
            f"Steps {steps}"
        )

    env.close()

    # ── Save model ────────────────────────────────────────────────────────────
    agent.save("dqn_model.pth")

    # ── Save CSV log ──────────────────────────────────────────────────────────
    with open("training_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["episode", "reward", "epsilon", "avg_waiting_time"]
        )
        writer.writeheader()
        writer.writerows(log_rows)
    print("Training log saved → training_log.csv")

    # ── Plot ──────────────────────────────────────────────────────────────────
    episodes = list(range(1, NUM_EPISODES + 1))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    ax = axes[0]
    ax.plot(episodes, ep_rewards, alpha=0.35, color="steelblue", label="Raw")
    ax.plot(episodes, smooth(ep_rewards), color="steelblue", lw=2, label="Smoothed")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("DQN Training — Total Reward per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(episodes, ep_waiting_times, alpha=0.35, color="darkorange", label="Raw")
    ax.plot(episodes, smooth(ep_waiting_times), color="darkorange", lw=2, label="Smoothed")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Waiting Time (s)")
    ax.set_title("DQN Training — Average Waiting Time per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reward_plot.png", dpi=150)
    print("Plot saved → reward_plot.png")
    plt.close()

    print("\nTraining complete.")
    print(f"  Last-10 avg reward    : {np.mean(ep_rewards[-10:]):.2f}")
    print(f"  Last-10 avg wait time : {np.mean(ep_waiting_times[-10:]):.3f}s")


# ── Correct transition caching (replaces simplified loop above) ───────────────

def main_correct():
    """
    Identical to main() but with proper (s, a, r, s', done) storage.
    This version stores the *previous* observation as s and the *current* as s'.
    """
    print("=" * 60)
    print(" DQN Traffic Light Training  (correct s/s' caching)")
    print(f" Episodes : {NUM_EPISODES}")
    print(f" Sim time : {NUM_SECONDS}s  |  Step : {DELTA_TIME}s")
    print("=" * 60)

    env = make_env()

    obs_init, _ = env.reset()
    input_dim  = env.observation_space.shape[0]
    output_dim = env.action_space.n

    agent = DQNAgent(input_dim=input_dim, output_dim=output_dim)

    log_rows         = []
    ep_rewards       = []
    ep_waiting_times = []

    for ep in range(1, NUM_EPISODES + 1):
        obs, _          = env.reset()
        total_reward    = 0.0
        total_waiting   = 0.0
        steps           = 0
        terminated      = False
        truncated       = False

        while not (terminated or truncated):
            prev_obs = obs
            action   = agent.select_action(prev_obs)
            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            agent.store_transition(prev_obs, action, reward, obs, done)
            agent.train_step()

            total_reward  += reward
            total_waiting += float(info.get("system_mean_waiting_time", 0.0))
            steps         += 1

        agent.decay_epsilon()

        avg_wait = total_waiting / steps if steps > 0 else 0.0
        ep_rewards.append(total_reward)
        ep_waiting_times.append(avg_wait)

        row = {
            "episode":          ep,
            "reward":           round(total_reward, 4),
            "epsilon":          round(agent.epsilon, 6),
            "avg_waiting_time": round(avg_wait, 4),
        }
        log_rows.append(row)

        print(
            f"Ep {ep:3d}/{NUM_EPISODES} | "
            f"Reward {total_reward:8.2f} | "
            f"ε {agent.epsilon:.4f} | "
            f"Avg wait {avg_wait:.3f}s | "
            f"Steps {steps}"
        )

    env.close()

    agent.save("dqn_model.pth")

    with open("training_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["episode", "reward", "epsilon", "avg_waiting_time"]
        )
        writer.writeheader()
        writer.writerows(log_rows)
    print("Training log saved → training_log.csv")

    episodes = list(range(1, NUM_EPISODES + 1))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    ax = axes[0]
    ax.plot(episodes, ep_rewards, alpha=0.35, color="steelblue", label="Raw")
    ax.plot(episodes, smooth(ep_rewards), color="steelblue", lw=2, label="Smoothed")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("DQN Training — Total Reward per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(episodes, ep_waiting_times, alpha=0.35, color="darkorange", label="Raw")
    ax.plot(episodes, smooth(ep_waiting_times), color="darkorange", lw=2, label="Smoothed")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Waiting Time (s)")
    ax.set_title("DQN Training — Average Waiting Time per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reward_plot.png", dpi=150)
    print("Plot saved → reward_plot.png")
    plt.close()

    print("\nTraining complete.")
    print(f"  Last-10 avg reward    : {np.mean(ep_rewards[-10:]):.2f}")
    print(f"  Last-10 avg wait time : {np.mean(ep_waiting_times[-10:]):.3f}s")


if __name__ == "__main__":
    main_correct()
