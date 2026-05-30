# Smart Traffic Light Control using DQN

**Course:** DAM303 — Deep Reinforcement Learning  
**Intersection:** Thimphu plus-shaped network (simulated in SUMO)

---

## What This Project Does

This project trains a Deep Q-Network (DQN) agent to control a traffic light at a simulated intersection in Thimphu, Bhutan. Instead of using a fixed timer (like real-world traffic lights), the agent learns to decide when to change the signal based on live traffic conditions. The result is a **73.3% reduction in average vehicle waiting time**.

---

## Project Files

| File | What it does |
|------|-------------|
| `dqn_agent.py` | Defines the DQN agent — the neural network, replay buffer, training logic, and save/load functions |
| `train_dqn.py` | Runs the SUMO simulation for 50 episodes and trains the agent, saving the model and reward plots |
| `run_baseline.py` | Runs the fixed-time signal (standard 42s green + 3s yellow) and records average waiting time |
| `run_trained_agent.py` | Loads the saved DQN model and runs it in the simulation to evaluate performance |
| `compare_results.py` | Compares baseline vs DQN results and generates the comparison bar chart |

---

## How to Run

### 1. Install dependencies

```bash
pip install torch numpy sumo-rl
```

Make sure SUMO is installed and the `SUMO_HOME` environment variable is set.

### 2. Run the fixed-time baseline

```bash
python run_baseline.py
```

This records how the standard fixed-timer signal performs. Results are saved to `baseline_results.txt`.

### 3. Train the DQN agent

```bash
python train_dqn.py
```

This runs 50 training episodes in SUMO. The trained model is saved as `dqn_model.pth` and a reward plot is saved as `reward_plot.png`.

### 4. Evaluate the trained agent

```bash
python run_trained_agent.py
```

Loads `dqn_model.pth` and runs the agent in the simulation to measure its performance.

### 5. Compare results

```bash
python compare_results.py
```

Generates `comparison_plot.png` showing the before/after waiting times side by side.

---

## DQN Architecture

```
Input Layer (11 neurons)
       ↓
Hidden Layer 1 (128 neurons) + ReLU
       ↓
Hidden Layer 2 (128 neurons) + ReLU
       ↓
Output Layer (2 neurons — one per traffic phase)
```

- **11 inputs:** vehicle queue lengths, waiting times, and current phase info from the simulation
- **2 outputs:** Q-values for each possible traffic light action (keep current phase or switch)
- The agent picks the action with the highest Q-value

---

## Key Concepts Used

### Experience Replay
Instead of learning from each moment immediately, the agent stores its experiences (state, action, reward, next state) in a memory buffer of 10,000 entries. It then randomly samples batches of 32 to train on — this breaks correlations in the data and makes learning more stable.

### Target Network
Two copies of the neural network are kept: an **online network** (being trained) and a **target network** (frozen). The target network provides stable Q-value targets during training and is updated every 500 steps with a hard copy of the online network's weights.

### Epsilon-Greedy Exploration
At the start, the agent explores randomly (epsilon = 1.0). As training progresses, epsilon decays by 0.5% each episode (multiplied by 0.995), so the agent gradually shifts from random exploration to using what it has learned. The minimum epsilon is 0.01.

---

## Results

| Method | Avg. Waiting Time | 
|--------|------------------|
| Fixed-Time Signal (baseline) | 4.15 seconds |
| DQN Agent (after 50 episodes) | 1.11 seconds |
| **Improvement** | **73.3% reduction** |

The DQN agent learns to detect when one road has a heavy queue and switches the signal earlier, rather than waiting for a fixed timer to expire.

---

## Dependencies

- Python 3.10+
- [SUMO](https://sumo.dlr.de/) (traffic simulator)
- [sumo-rl](https://github.com/LucasAlegre/sumo-rl) (gym wrapper for SUMO)
- PyTorch
- NumPy
- Matplotlib
