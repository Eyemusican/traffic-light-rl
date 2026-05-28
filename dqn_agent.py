"""
DQN Agent for Traffic Light Control
DAM303 Deep Reinforcement Learning — Final Project

Architecture:
  Input  →  Linear(128)  →  ReLU  →  Linear(128)  →  ReLU  →  Output
Target network updated every 500 optimiser steps (hard copy).
Epsilon decays multiplicatively by 0.995 at the end of each episode.
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ── Neural Network ────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """Two-hidden-layer fully-connected Q-network."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-capacity circular buffer storing (s, a, r, s', done) tuples."""

    def __init__(self, capacity: int = 10_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    Deep Q-Network agent.

    Parameters
    ----------
    input_dim  : size of the observation vector (auto-detected from SUMO env)
    output_dim : number of discrete actions (auto-detected from SUMO env)
    """

    # Hyper-parameters
    GAMMA            = 0.99
    LR               = 0.001
    BATCH_SIZE       = 32
    EPSILON_START    = 1.0
    EPSILON_MIN      = 0.01
    EPSILON_DECAY    = 0.995   # multiplied at the end of each episode
    TARGET_UPDATE    = 500     # hard update every N optimiser steps
    BUFFER_CAPACITY  = 10_000

    def __init__(self, input_dim: int, output_dim: int):
        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.epsilon    = self.EPSILON_START
        self._step      = 0                    # counts optimiser steps

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DQNAgent] device={self.device}  state={input_dim}  actions={output_dim}")

        # Online and target networks
        self.q_net      = QNetwork(input_dim, output_dim).to(self.device)
        self.target_net = QNetwork(input_dim, output_dim).to(self.device)
        self.update_target_network()          # sync weights at init
        self.target_net.eval()

        self.optimiser  = optim.Adam(self.q_net.parameters(), lr=self.LR, weight_decay=0.0)
        self.loss_fn    = nn.MSELoss()
        self.buffer     = ReplayBuffer(self.BUFFER_CAPACITY)

    # ── Public API ────────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray) -> int:
        """ε-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, self.output_dim - 1)
        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return int(self.q_net(s).argmax(dim=1).item())

    def store_transition(self, state, action, reward, next_state, done):
        """Add one transition to the replay buffer."""
        self.buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        """
        Sample a mini-batch and perform one gradient update.
        Returns the loss value, or None if the buffer is too small.
        """
        if len(self.buffer) < self.BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.BATCH_SIZE)

        s  = torch.tensor(states,      device=self.device)
        a  = torch.tensor(actions,     device=self.device)
        r  = torch.tensor(rewards,     device=self.device)
        ns = torch.tensor(next_states, device=self.device)
        d  = torch.tensor(dones,       device=self.device)

        # Q(s, a)  — online network
        current_q = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # max_a' Q_target(s', a')  — frozen target network
        with torch.no_grad():
            max_next_q = self.target_net(ns).max(dim=1).values
            target_q   = r + self.GAMMA * max_next_q * (1.0 - d)

        loss = self.loss_fn(current_q, target_q)
        self.optimiser.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients in early training
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimiser.step()

        self._step += 1
        if self._step % self.TARGET_UPDATE == 0:
            self.update_target_network()

        return loss.item()

    def update_target_network(self):
        """Hard copy: θ_target ← θ_online."""
        self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self):
        """Call once at the end of every episode."""
        self.epsilon = max(self.EPSILON_MIN, self.epsilon * self.EPSILON_DECAY)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save({
            "q_net":      self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimiser":  self.optimiser.state_dict(),
            "epsilon":    self.epsilon,
            "step":       self._step,
            "input_dim":  self.input_dim,
            "output_dim": self.output_dim,
        }, path)
        print(f"[DQNAgent] model saved → {path}")

    @classmethod
    def load(cls, path: str) -> "DQNAgent":
        ckpt   = torch.load(path, map_location="cpu", weights_only=False)
        agent  = cls(ckpt["input_dim"], ckpt["output_dim"])
        agent.q_net.load_state_dict(ckpt["q_net"])
        agent.target_net.load_state_dict(ckpt["target_net"])
        agent.optimiser.load_state_dict(ckpt["optimiser"])
        agent.epsilon = ckpt["epsilon"]
        agent._step   = ckpt["step"]
        print(f"[DQNAgent] model loaded ← {path}")
        return agent
