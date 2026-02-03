# Q-Learning and Deep Q-Networks (DQN)

> From tabular Q-learning to deep neural network approximators: algorithms, architectures, and practical training techniques.

## Table of Contents

1. [Tabular Q-Learning](#tabular-q-learning)
2. [Epsilon-Greedy Exploration](#epsilon-greedy-exploration)
3. [Convergence Properties](#convergence-properties)
4. [Deep Q-Network (DQN)](#deep-q-network-dqn)
5. [Experience Replay](#experience-replay)
6. [Target Network](#target-network)
7. [Double DQN](#double-dqn)
8. [Dueling DQN](#dueling-dqn)
9. [Prioritized Experience Replay](#prioritized-experience-replay)
10. [Practical DQN Training Tips](#practical-dqn-training-tips)
11. [Quick Reference](#quick-reference)

---

## Tabular Q-Learning

### The Algorithm

```
Q-Learning Update Rule:

  Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]
                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                          TD Target - Current Estimate
                                        = TD Error (delta)

Where:
- alpha  = learning rate (step size)
- gamma  = discount factor
- r      = immediate reward
- s'     = next state
- max_{a'} Q(s', a') = best estimated future value (off-policy!)
```

### Complete Implementation

```python
import numpy as np
import gymnasium as gym

def q_learning(env, episodes=10000, alpha=0.1, gamma=0.99,
               epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
    """
    Tabular Q-Learning for discrete state and action spaces.
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions))

    epsilon = epsilon_start
    rewards_history = []

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = env.action_space.sample()  # Explore
            else:
                action = np.argmax(Q[state])         # Exploit

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Q-Learning update (off-policy: uses max over next actions)
            best_next = np.max(Q[next_state]) if not done else 0.0
            td_target = reward + gamma * best_next
            td_error = td_target - Q[state, action]
            Q[state, action] += alpha * td_error

            state = next_state
            total_reward += reward

        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        rewards_history.append(total_reward)

        if (ep + 1) % 1000 == 0:
            avg = np.mean(rewards_history[-100:])
            print(f"Episode {ep+1}, Avg Reward: {avg:.2f}, Epsilon: {epsilon:.3f}")

    return Q

# Usage with FrozenLake
env = gym.make("FrozenLake-v1", is_slippery=False)
Q_table = q_learning(env)
print("Learned Q-table:\n", Q_table.round(2))
```

### SARSA Comparison (On-Policy)

```python
# SARSA uses the ACTUAL next action (on-policy)
# Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s', a') - Q(s,a)]
#                                          ^^^^ actual next action from policy

# Q-Learning uses the BEST next action (off-policy)
# Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s,a)]
#                                          ^^^^^^ greedy max

# SARSA is more conservative (learns safe policies)
# Q-Learning is more aggressive (learns optimal policies)
```

---

## Epsilon-Greedy Exploration

### The Exploration-Exploitation Tradeoff

```
Problem: How should the agent choose actions?

├─ Always greedy (exploit): Gets stuck in local optima, never discovers better strategies
├─ Always random (explore): Never leverages what it learned
└─ Epsilon-greedy: Best of both worlds

With probability epsilon:    choose random action (EXPLORE)
With probability 1-epsilon:  choose argmax_a Q(s,a) (EXPLOIT)
```

### Decay Schedules

```python
# Linear decay
epsilon = max(epsilon_end, epsilon_start - episode / decay_steps)

# Exponential decay (most common)
epsilon = max(epsilon_end, epsilon_start * (decay_rate ** episode))

# Step decay
if episode > warmup_episodes:
    epsilon = epsilon_end
```

### Alternative Exploration Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **Epsilon-greedy** | Random with probability epsilon | Simple, default choice |
| **Boltzmann (softmax)** | Sample proportional to Q-values | Prefer promising actions |
| **UCB** | Bonus for rarely-visited state-actions | Theoretical guarantees |
| **Noisy Networks** | Learnable noise in network weights | Deep RL, no epsilon needed |

---

## Convergence Properties

```
Q-Learning Convergence Theorem:

Tabular Q-learning converges to Q* (optimal) if:
1. All state-action pairs are visited infinitely often
2. Learning rate alpha satisfies:
   - Σ alpha_t = ∞     (enough total learning)
   - Σ alpha_t^2 < ∞   (learning rate decreases)
3. The MDP has bounded rewards

In practice:
- Fixed alpha works (e.g., 0.1) but technically violates condition 2
- Epsilon must decay but stay > 0 (ensures condition 1)
- Convergence is to Q*, regardless of the exploration policy (off-policy!)
```

---

## Deep Q-Network (DQN)

### Why Go Deep?

```
Problem: Tabular Q-learning fails when:
├─ State space is large (e.g., 210x160x3 Atari frames)
├─ State space is continuous (e.g., robot joint angles)
└─ Generalization is needed (similar states should have similar Q-values)

Solution: Approximate Q(s, a) with a neural network Q(s, a; theta)
```

### DQN Architecture

```python
import torch
import torch.nn as nn
import torch.optim as optim

class DQN(nn.Module):
    """
    Deep Q-Network: maps state -> Q-values for all actions.
    Output has one node per action (no action input needed).
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)  # One Q-value per action
        )

    def forward(self, state):
        return self.network(state)  # Returns Q(s, a) for all a

    def select_action(self, state, epsilon):
        """Epsilon-greedy action selection."""
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.network[-1].out_features, (1,)).item()
        with torch.no_grad():
            q_values = self.forward(state)
            return q_values.argmax(dim=-1).item()
```

### DQN for Atari (Convolutional)

```python
class AtariDQN(nn.Module):
    """DQN with convolutional layers for pixel observations."""
    def __init__(self, n_actions):
        super().__init__()
        # Input: (4, 84, 84) — 4 stacked grayscale frames
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),  # -> (32, 20, 20)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), # -> (64, 9, 9)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), # -> (64, 7, 7)
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        x = x.float() / 255.0  # Normalize pixels to [0, 1]
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # Flatten
        return self.fc(x)
```

---

## Experience Replay

### Why It Helps

```
Problem without replay:
1. Consecutive samples are highly correlated (agent walks left, left, left...)
2. Neural networks assume i.i.d. training data
3. Recent experience overwrites old knowledge (catastrophic forgetting)

Solution — Replay Buffer:
1. Store transitions (s, a, r, s', done) in a buffer
2. Sample RANDOM mini-batches for training
3. Breaks correlations and enables reuse of rare experiences
```

### Implementation

```python
import random
from collections import deque, namedtuple

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        # Unpack into separate tensors
        states = torch.stack([t.state for t in batch])
        actions = torch.tensor([t.action for t in batch], dtype=torch.long)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_states = torch.stack([t.next_state for t in batch])
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)
```

---

## Target Network

### The Instability Problem

```
Problem: In DQN, the target for the update is:
  y = r + gamma * max_a' Q(s', a'; theta)

But theta is being UPDATED at every step!
The target moves while we are chasing it → oscillations and divergence.

Solution — Target Network:
  y = r + gamma * max_a' Q(s', a'; theta_target)

theta_target is a FROZEN copy of theta, updated slowly:
- Hard update: theta_target <- theta every N steps
- Soft update: theta_target <- tau * theta + (1-tau) * theta_target  (Polyak averaging)
```

### Complete DQN Training Loop

```python
def train_dqn(env, episodes=1000, batch_size=64, gamma=0.99, lr=1e-4,
              buffer_size=100000, target_update_freq=1000,
              epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Online and target networks
    q_network = DQN(state_dim, action_dim)
    target_network = DQN(state_dim, action_dim)
    target_network.load_state_dict(q_network.state_dict())  # Copy weights
    target_network.eval()  # Target never trains directly

    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_size)
    epsilon = epsilon_start
    total_steps = 0

    for ep in range(episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).unsqueeze(0)
        episode_reward = 0
        done = False

        while not done:
            # Select action
            action = q_network.select_action(state, epsilon)

            # Step environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).unsqueeze(0)

            # Store transition
            replay_buffer.push(state.squeeze(0), action, reward,
                               next_state.squeeze(0), float(done))

            state = next_state
            episode_reward += reward
            total_steps += 1

            # Train if enough samples
            if len(replay_buffer) >= batch_size:
                states, actions, rewards, next_states, dones = \
                    replay_buffer.sample(batch_size)

                # Current Q-values for chosen actions
                current_q = q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

                # Target Q-values (from frozen target network)
                with torch.no_grad():
                    next_q = target_network(next_states).max(dim=1)[0]
                    target_q = rewards + gamma * next_q * (1 - dones)

                # Update
                loss = nn.MSELoss()(current_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
                optimizer.step()

            # Update target network periodically
            if total_steps % target_update_freq == 0:
                target_network.load_state_dict(q_network.state_dict())

        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}, Reward: {episode_reward:.1f}, Epsilon: {epsilon:.3f}")

    return q_network

# Usage
env = gym.make("CartPole-v1")
trained_model = train_dqn(env)
```

---

## Double DQN

### The Overestimation Problem

```
Standard DQN target:
  y = r + gamma * max_a' Q(s', a'; theta_target)

Problem: max operator causes SYSTEMATIC overestimation of Q-values.
  E[max_a Q(s,a)] >= max_a E[Q(s,a)]  (Jensen's inequality)

Noise in Q-estimates gets amplified by max → values drift upward.
```

### Double DQN Fix

```python
# Standard DQN: target network selects AND evaluates
with torch.no_grad():
    next_q = target_network(next_states).max(dim=1)[0]

# Double DQN: online network SELECTS, target network EVALUATES
with torch.no_grad():
    # Step 1: Online network picks the best action
    best_actions = q_network(next_states).argmax(dim=1, keepdim=True)
    # Step 2: Target network evaluates that action
    next_q = target_network(next_states).gather(1, best_actions).squeeze(1)

# Rest of the update is identical
target_q = rewards + gamma * next_q * (1 - dones)
```

---

## Dueling DQN

### Architecture Insight

```
Standard DQN output:  Q(s, a) for each action

Dueling DQN splits Q into:
  Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)

Where:
  V(s)    = State value (how good is this state regardless of action?)
  A(s, a) = Advantage (how much better is action a vs average?)

Why it helps:
- In many states, the action choice barely matters
- V(s) learns state quality efficiently without needing to try every action
- Advantage identifies WHICH actions matter in WHICH states
```

### Implementation

```python
class DuelingDQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        # Shared feature extractor
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Advantage stream: A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        features = self.features(state)
        value = self.value_stream(features)          # (batch, 1)
        advantage = self.advantage_stream(features)  # (batch, n_actions)
        # Combine: Q = V + (A - mean(A))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q_values
```

---

## Prioritized Experience Replay

### Idea

```
Standard replay: Sample uniformly at random → wastes time on "boring" transitions

Prioritized replay: Sample proportional to TD error
- High TD error = surprising transition = more to learn from
- Low TD error  = already well-predicted = less useful

Priority of transition i:
  p_i = |delta_i| + epsilon   (proportional)
  P(i) = p_i^alpha / Σ p_j^alpha

Where alpha controls how much prioritization (0 = uniform, 1 = full priority)

Importance sampling correction (to fix bias):
  w_i = (1 / (N * P(i)))^beta
  Normalize: w_i / max(w)
```

### Simplified Implementation

```python
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0

    def push(self, *args):
        max_priority = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append(Transition(*args))
        else:
            self.buffer[self.position] = Transition(*args)
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        N = len(self.buffer)
        probs = self.priorities[:N] ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(N, batch_size, p=probs, replace=False)
        samples = [self.buffer[i] for i in indices]

        # Importance sampling weights
        weights = (N * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.FloatTensor(weights)

        return samples, indices, weights

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6
```

---

## Practical DQN Training Tips

### Hyperparameter Guidelines

| Parameter | Typical Value | Notes |
|-----------|---------------|-------|
| Learning rate | 1e-4 to 3e-4 | Lower is safer; Adam optimizer |
| Batch size | 32 to 128 | 64 is a solid default |
| Replay buffer size | 100K to 1M | Depends on available memory |
| Target update freq | 1000 to 10000 steps | Or soft update tau=0.005 |
| Gamma | 0.99 | Rarely needs changing |
| Epsilon decay | Over 50K-100K steps | From 1.0 to 0.01 |
| Min replay size | 10000 | Fill buffer before training |
| Gradient clipping | max_norm=1.0 or 10.0 | Prevents exploding gradients |

### Common Debugging Checklist

```
DQN Not Learning? Check:

1. [ ] Is replay buffer large enough? (min 10K before training)
2. [ ] Is epsilon decaying? (start=1.0, end=0.01)
3. [ ] Are target network updates happening? (every 1K-10K steps)
4. [ ] Is gradient clipping enabled? (clip_grad_norm_ = 1.0)
5. [ ] Is learning rate appropriate? (try 1e-4 with Adam)
6. [ ] Are rewards scaled reasonably? (clip to [-1, 1] for Atari)
7. [ ] Is the done flag handled correctly? (no bootstrap when done)
8. [ ] Are observations normalized? ([0,1] or standardized)
9. [ ] Is the network large enough? (2 hidden layers, 128-256 units)
10.[ ] Monitor Q-value magnitudes — if exploding, reduce lr or clip
```

### Reward Clipping and Normalization

```python
# Atari-style reward clipping
reward = np.clip(reward, -1.0, 1.0)

# Running reward normalization (more general)
class RewardNormalizer:
    def __init__(self):
        self.mean = 0
        self.var = 1
        self.count = 0

    def normalize(self, reward):
        self.count += 1
        old_mean = self.mean
        self.mean += (reward - self.mean) / self.count
        self.var += (reward - old_mean) * (reward - self.mean)
        std = max(np.sqrt(self.var / self.count), 1e-8)
        return (reward - self.mean) / std
```

---

## Quick Reference

### DQN Variants Summary

```
DQN Evolution:

DQN (2015)
├── + Experience Replay (break correlations)
├── + Target Network (stabilize targets)
│
├─► Double DQN (2016): Fix Q-value overestimation
│     Use online net to SELECT, target net to EVALUATE
│
├─► Dueling DQN (2016): Split Q = V + A
│     Better state evaluation when actions don't matter much
│
├─► Prioritized ER (2016): Sample important transitions more
│     Priority proportional to TD error
│
└─► Rainbow (2018): Combine ALL the above + more
      DQN + Double + Dueling + PER + Noisy Nets + C51 + n-step
```

### Code Pattern: Soft Target Update

```python
# Soft update (Polyak averaging) — smoother than hard copy
def soft_update(target_net, online_net, tau=0.005):
    for target_param, online_param in zip(target_net.parameters(),
                                           online_net.parameters()):
        target_param.data.copy_(
            tau * online_param.data + (1 - tau) * target_param.data
        )

# Call after every training step (or every N steps)
soft_update(target_network, q_network, tau=0.005)
```

---

## See Also

**Prerequisites**
- [RL Fundamentals](./rl_fundamentals.md) - MDP definition, value functions, Bellman equations, and TD learning that underpin Q-Learning
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop mechanics used in DQN training

**Related Methods**
- [Policy Gradient Methods](./policy_gradient.md) - Alternative approach (REINFORCE, PPO) that directly optimizes the policy instead of learning Q-values

**Practical Implementation**
- [Gymnasium Environments](./gym_environments.md) - Setting up CartPole, Atari, and custom environments for DQN training
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization relevant for large replay buffers and batch training
