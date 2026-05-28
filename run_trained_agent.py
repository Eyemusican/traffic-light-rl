"""
Run Trained DQN Agent — Thimphu Traffic Light Control
DAM303 Deep Reinforcement Learning — Final Project

Loads a saved DQN model and runs one episode with SUMO-GUI so the
traffic light behaviour can be visualised.  Epsilon is set to 0 so the
agent always picks the greedy action (pure exploitation).

Usage:
    python run_trained_agent.py
    python run_trained_agent.py --model dqn_model.pth
"""

import argparse
import os
import sys

import numpy as np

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

from dqn_agent import DQNAgent

NET_FILE   = "thimphu.net.xml"
ROUTE_FILE = "thimphu_new.rou.xml"


def main(model_path: str = "dqn_model.pth"):
    if not os.path.exists(model_path):
        print(f"ERROR: {model_path} not found.  Run train_dqn.py first.")
        sys.exit(1)
    if not os.path.exists(NET_FILE):
        print(f"ERROR: {NET_FILE} not found.")
        sys.exit(1)
    if not os.path.exists(ROUTE_FILE):
        print(f"ERROR: {ROUTE_FILE} not found.")
        sys.exit(1)

    agent = DQNAgent.load(model_path)
    agent.epsilon = 0.0  # pure exploitation — no random actions

    print("=" * 55)
    print(" Running Trained DQN Agent (GUI)")
    print(f" Model  : {model_path}")
    print(f" ε      : {agent.epsilon}  (greedy)")
    print("=" * 55)

    env = sumo_rl.SumoEnvironment(
        net_file    = NET_FILE,
        route_file  = ROUTE_FILE,
        use_gui     = True,
        num_seconds = 1000,
        single_agent= True,
        delta_time  = 5,
        yellow_time = 3,
        sumo_warnings = False,
        time_to_teleport = -1,
        sumo_seed   = 42,
    )

    obs, _ = env.reset()

    import traci
    try:
        traci.gui.setDelay("View #0", 100)
    except Exception:
        pass  # GUI view not available in this SUMO build
    total_reward  = 0.0
    total_waiting = 0.0
    steps         = 0
    terminated    = False
    truncated     = False

    while not (terminated or truncated):
        action = agent.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward  += reward
        total_waiting += float(info.get("system_mean_waiting_time", 0.0))
        steps         += 1

    env.close()

    avg_wait = total_waiting / steps if steps > 0 else 0.0
    print()
    print(f"Episode finished  ({steps} steps)")
    print(f"  Total reward      : {total_reward:.2f}")
    print(f"  Avg waiting time  : {avg_wait:.4f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualise trained DQN agent in SUMO-GUI")
    parser.add_argument("--model", default="dqn_model.pth", help="Path to saved model")
    args = parser.parse_args()
    main(args.model)
