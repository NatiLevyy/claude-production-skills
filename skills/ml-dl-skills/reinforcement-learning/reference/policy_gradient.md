# Policy Gradient Methods

> Direct policy optimization: REINFORCE, Actor-Critic, PPO, and when to use policy gradients over value-based methods.

## Table of Contents

1. [Why Policy Gradients?](#why-policy-gradients)
2. [REINFORCE Algorithm](#reinforce-algorithm)
3. [Baseline for Variance Reduction](#baseline-for-variance-reduction)
4. [Actor-Critic Architecture](#actor-critic-architecture)
5. [Advantage Function and GAE](#advantage-function-and-gae)
6. [A2C (Advantage Actor-Critic)](#a2c-advantage-actor-critic)
7. [PPO (Proximal Policy Optimization)](#ppo-proximal-policy-optimization)
8. [PPO Hyperparameters](#ppo-hyperparameters)
9. [Policy Gradient vs Value-Based](#policy-gradient-vs-value-based)
10. [Quick Reference](#quick-reference)

---

## Why Policy Gradients?

### Motivation

```
Value-based methods (DQN) learn Q(s, a) then derive policy: pi(s) = argmax_a Q(s,a)

Problems:
├─ Only works for DISCRETE actions (argmax over finite set)
├─ Small Q-value changes can cause large policy changes (argmax is discontinuous)
└─ Cannot represent stochastic policies (sometimes you NEED randomness)

Policy gradient methods learn the policy DIRECTLY: pi_theta(a|s)
├─ Works for continuous AND discrete actions
├─ Smooth policy updates (small theta change = small policy change)
├─ Can learn stochastic policies naturally
└─ Better for high-dimensional action spaces (robotics, control)
```

---

## REINFORCE Algorithm

### Policy Gradient Theorem

```
Objective: Maximize expected return
  J(theta) = E_pi[G_t] = E_pi[sum of discounted rewards]

Policy Gradient Theorem:
  nabla_theta J(theta) = E_pi[sum_{t=0}^T nabla_theta log pi_theta(a_t|s_t) * G_t]

Intuition:
- If action a_t led to HIGH return G_t → increase log pi(a_t|s_t) → make a_t MORE likely
- If action a_t led to LOW return G_t  → decrease log pi(a_t|s_t) → make a_t LESS likely
- The gradient is weighted by how good the outcome was
```

### REINFORCE Implementation

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym

class PolicyNetwork(nn.Module):
    """Simple policy network for discrete actions."""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, state):
        return self.network(state)

    def get_action(self, state):
        probs = self.forward(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)


def reinforce(env, episodes=2000, gamma=0.99, lr=1e-3):
    """
    REINFORCE: Monte Carlo policy gradient.
    Must complete full episodes before updating.
    """
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    for ep in range(episodes):
        log_probs = []
        rewards = []

        state, _ = env.reset()
        done = False

        # Collect full episode
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action, log_prob = policy.get_action(state_tensor)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            log_probs.append(log_prob)
            rewards.append(reward)
            state = next_state

        # Compute discounted returns (backwards)
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)

        # Normalize returns (variance reduction trick)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy gradient loss
        loss = 0
        for log_prob, G_t in zip(log_probs, returns):
            loss -= log_prob * G_t  # Negative because we MAXIMIZE J

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (ep + 1) % 100 == 0:
            print(f"Episode {ep+1}, Total Reward: {sum(rewards):.1f}")

    return policy

# Usage
env = gym.make("CartPole-v1")
trained_policy = reinforce(env)
```

### REINFORCE for Continuous Actions

```python
class ContinuousPolicy(nn.Module):
    """Policy that outputs a Gaussian distribution over continuous actions."""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))  # Learnable std

    def forward(self, state):
        features = self.shared(state)
        mean = self.mean_head(features)
        std = self.log_std.exp()
        return mean, std

    def get_action(self, state):
        mean, std = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)  # Sum over action dimensions
        return action.detach().numpy().flatten(), log_prob
```

---

## Baseline for Variance Reduction

### The Problem with Raw REINFORCE

```
REINFORCE gradient: nabla J = E[log pi(a|s) * G_t]

Problem: G_t has very high variance
- Episode 1: G_t = 200 (all actions get credit)
- Episode 2: G_t = 50  (all actions get penalized)
- Even random noise in returns causes large gradient swings

Solution — Subtract a baseline b(s):
  nabla J = E[log pi(a|s) * (G_t - b(s_t))]

Key insight: Subtracting any baseline that doesn't depend on action
             does NOT change the expected gradient (still unbiased!)
             but can dramatically reduce VARIANCE.

Common baselines:
├─ Constant: b = average of returns (simple)
├─ State-dependent: b(s) = V(s) (learned value function)
└─ G_t - V(s_t) = Advantage A(s_t, a_t) (best choice)
```

```python
# Simple baseline: running average of returns
class RunningBaseline:
    def __init__(self):
        self.mean = 0
        self.count = 0

    def update(self, returns):
        for G in returns:
            self.count += 1
            self.mean += (G - self.mean) / self.count

    def get(self):
        return self.mean

# With baseline in REINFORCE:
baseline = RunningBaseline()
# ... after collecting episode ...
baseline.update(returns)
advantages = returns - baseline.get()
loss = -(log_probs_tensor * advantages).sum()
```

---

## Actor-Critic Architecture

### Two Networks Working Together

```
Actor-Critic splits the work:

ACTOR  (Policy Network):  pi_theta(a|s)  → which action to take
CRITIC (Value Network):   V_phi(s)       → how good is this state

Update flow:
1. Actor takes action a in state s
2. Environment returns r, s'
3. Critic computes TD error: delta = r + gamma * V(s') - V(s)
4. Update Critic: minimize TD error (value regression)
5. Update Actor: policy gradient weighted by delta (advantage estimate)

Advantage: No need to wait for episode end (unlike REINFORCE)!
Can update at every step using TD error as advantage estimate.
```

### Implementation

```python
class ActorCritic(nn.Module):
    """Combined Actor-Critic with shared feature extractor."""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        # Shared layers (optional but common)
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        # Critic head (value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        features = self.shared(state)
        action_probs = self.actor(features)
        state_value = self.critic(features)
        return action_probs, state_value

    def get_action(self, state):
        probs, value = self.forward(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value
```

---

## Advantage Function and GAE

### Advantage Estimators

```
The advantage A(s_t, a_t) measures how much better action a is than average.

Different estimators (bias-variance tradeoff):

1-step TD advantage (high bias, low variance):
  A_t = r_t + gamma * V(s_{t+1}) - V(s_t) = delta_t

Monte Carlo advantage (no bias, high variance):
  A_t = G_t - V(s_t) = (r_t + gamma*r_{t+1} + ...) - V(s_t)

GAE (tunable tradeoff):
  A_t^{GAE} = sum_{l=0}^{T-t} (gamma * lambda)^l * delta_{t+l}

  lambda = 0 → 1-step TD (biased, low variance)
  lambda = 1 → Monte Carlo (unbiased, high variance)
  lambda = 0.95 is a common sweet spot
```

### GAE Implementation

```python
def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    Generalized Advantage Estimation (GAE-lambda).

    Args:
        rewards: list of rewards [r_0, r_1, ..., r_T]
        values:  list of V(s) predictions [V(s_0), V(s_1), ..., V(s_T), V(s_{T+1})]
        dones:   list of done flags [d_0, d_1, ..., d_T]
        gamma:   discount factor
        lam:     GAE lambda (0=TD, 1=MC)

    Returns:
        advantages: tensor of GAE advantages
        returns:    tensor of value targets (advantages + values)
    """
    advantages = []
    gae = 0

    # Iterate backwards through time
    for t in reversed(range(len(rewards))):
        if dones[t]:
            next_value = 0.0
        else:
            next_value = values[t + 1]

        # TD error at step t
        delta = rewards[t] + gamma * next_value - values[t]

        # GAE accumulation
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)

    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = advantages + torch.tensor(values[:-1], dtype=torch.float32)

    return advantages, returns
```

---

## A2C (Advantage Actor-Critic)

### Synchronous Actor-Critic

```
A2C = Advantage Actor-Critic (synchronous version of A3C)

Key features:
1. Uses advantage A(s,a) = r + gamma*V(s') - V(s) instead of raw returns
2. Multiple parallel environments for diverse experience
3. Synchronous updates (simpler than A3C's asynchronous approach)

Loss = Policy Loss + Value Loss Coefficient * Value Loss + Entropy Bonus

Policy Loss:  -E[log pi(a|s) * A(s,a)]      (maximize expected advantage)
Value Loss:   E[(V(s) - G_t)^2]              (minimize prediction error)
Entropy:      -E[sum pi(a|s) log pi(a|s)]    (encourage exploration)
```

```python
def a2c_update(model, optimizer, states, actions, returns, advantages,
               value_coef=0.5, entropy_coef=0.01):
    """Single A2C update step."""
    action_probs, values = model(states)
    dist = torch.distributions.Categorical(action_probs)

    # Policy loss (negative because we maximize)
    log_probs = dist.log_prob(actions)
    policy_loss = -(log_probs * advantages.detach()).mean()

    # Value loss
    value_loss = nn.MSELoss()(values.squeeze(), returns)

    # Entropy bonus (encourages exploration)
    entropy = dist.entropy().mean()

    # Combined loss
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
    optimizer.step()

    return policy_loss.item(), value_loss.item(), entropy.item()
```

---

## PPO (Proximal Policy Optimization)

### The Trust Region Idea

```
Problem with vanilla policy gradient:
- Too large an update → policy collapses (performance crash)
- Too small an update → painfully slow learning

PPO's solution: CLIP the policy update to stay "close" to the old policy.

Define the probability ratio:
  r_t(theta) = pi_theta(a_t | s_t) / pi_theta_old(a_t | s_t)

If r_t = 1.0 → new policy = old policy (no change)
If r_t > 1.0 → new policy is MORE likely to take this action
If r_t < 1.0 → new policy is LESS likely to take this action
```

### PPO-Clip Objective

```
L^CLIP(theta) = E[min(
    r_t(theta) * A_t,                           # Standard surrogate
    clip(r_t(theta), 1-epsilon, 1+epsilon) * A_t  # Clipped surrogate
)]

How clipping works:
- If A_t > 0 (good action): r_t is clipped at 1+epsilon
  → Prevents making a good action TOO much more likely
- If A_t < 0 (bad action):  r_t is clipped at 1-epsilon
  → Prevents making a bad action TOO much less likely

epsilon typically = 0.2 (allows ~20% policy change)
```

### Complete PPO Implementation

```python
class PPOAgent:
    def __init__(self, state_dim, action_dim, hidden_dim=64,
                 lr=3e-4, gamma=0.99, lam=0.95, clip_eps=0.2,
                 epochs_per_update=10, value_coef=0.5, entropy_coef=0.01):
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.epochs_per_update = epochs_per_update
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

        self.model = ActorCritic(state_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

    def collect_rollout(self, env, steps=2048):
        """Collect experience by running policy in environment."""
        states, actions, rewards, dones, log_probs, values = [], [], [], [], [], []

        state, _ = env.reset()
        for _ in range(steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action_probs, value = self.model(state_tensor)
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            states.append(state)
            actions.append(action.item())
            rewards.append(reward)
            dones.append(float(done))
            log_probs.append(dist.log_prob(action).item())
            values.append(value.item())

            state = next_state
            if done:
                state, _ = env.reset()

        # Bootstrap final value
        with torch.no_grad():
            _, last_value = self.model(torch.FloatTensor(state).unsqueeze(0))
        values.append(last_value.item())

        return states, actions, rewards, dones, log_probs, values

    def update(self, states, actions, rewards, dones, old_log_probs, values):
        """PPO update with clipped objective."""
        # Compute GAE advantages
        advantages, returns = compute_gae(rewards, values, dones,
                                          self.gamma, self.lam)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to tensors
        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(actions)
        old_log_probs_t = torch.FloatTensor(old_log_probs)

        # Multiple epochs over the same data (PPO can reuse data!)
        for epoch in range(self.epochs_per_update):
            action_probs, new_values = self.model(states_t)
            dist = torch.distributions.Categorical(action_probs)
            new_log_probs = dist.log_prob(actions_t)

            # Probability ratio
            ratio = torch.exp(new_log_probs - old_log_probs_t)

            # Clipped surrogate objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = nn.MSELoss()(new_values.squeeze(), returns)

            # Entropy bonus
            entropy = dist.entropy().mean()

            # Total loss
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.optimizer.step()


def train_ppo(env_name="CartPole-v1", total_steps=100000, rollout_steps=2048):
    """Complete PPO training loop."""
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = PPOAgent(state_dim, action_dim)
    steps_done = 0

    while steps_done < total_steps:
        states, actions, rewards, dones, log_probs, values = \
            agent.collect_rollout(env, rollout_steps)

        agent.update(states, actions, rewards, dones, log_probs, values)
        steps_done += rollout_steps

        # Evaluate
        eval_reward = evaluate_policy(agent, env)
        print(f"Steps: {steps_done}, Eval Reward: {eval_reward:.1f}")

    return agent


def evaluate_policy(agent, env, episodes=10):
    """Evaluate current policy without exploration."""
    total_rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                probs, _ = agent.model(state_tensor)
            action = probs.argmax(dim=-1).item()  # Greedy for evaluation
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        total_rewards.append(episode_reward)
    return np.mean(total_rewards)
```

---

## PPO Hyperparameters

### Recommended Values

| Parameter | Default | Range | Notes |
|-----------|---------|-------|-------|
| **clip_eps** | 0.2 | 0.1 - 0.3 | PPO clipping range |
| **lr** | 3e-4 | 1e-4 - 1e-3 | Often with linear decay |
| **gamma** | 0.99 | 0.95 - 0.999 | Discount factor |
| **lambda (GAE)** | 0.95 | 0.9 - 0.99 | Bias-variance tradeoff |
| **epochs_per_update** | 10 | 3 - 30 | Reuse each batch this many times |
| **rollout_steps** | 2048 | 128 - 4096 | Steps before each update |
| **mini_batch_size** | 64 | 32 - 256 | For SGD within each epoch |
| **value_coef** | 0.5 | 0.25 - 1.0 | Weight of value loss |
| **entropy_coef** | 0.01 | 0.0 - 0.05 | Exploration bonus |
| **max_grad_norm** | 0.5 | 0.5 - 1.0 | Gradient clipping |

### Learning Rate Schedule

```python
# Linear decay (most common for PPO)
def linear_schedule(initial_lr, total_steps):
    def schedule(step):
        fraction = 1.0 - step / total_steps
        return max(fraction * initial_lr, 1e-7)
    return schedule

# Usage with PyTorch scheduler
scheduler = optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambda step: max(1.0 - step / total_updates, 0.0)
)
```

---

## Policy Gradient vs Value-Based

### Decision Guide

```
Problem: Should I use Policy Gradient or Value-Based methods?
│
├─ Action space is CONTINUOUS? (e.g., robot torques, steering angles)
│   └─ Policy Gradient (PPO, SAC) — value-based needs discretization
│
├─ Action space is DISCRETE and small? (e.g., CartPole, Atari)
│   └─ Either works! DQN is simpler; PPO is more general
│
├─ Need a STOCHASTIC policy? (e.g., game theory, partial observability)
│   └─ Policy Gradient — DQN is inherently deterministic
│
├─ Sample efficiency is critical? (expensive simulator)
│   └─ Value-based (DQN with replay) or off-policy PG (SAC)
│
├─ Stability matters most? (don't want catastrophic drops)
│   └─ PPO — designed for stable updates
│
└─ Multi-agent or complex action dependencies?
    └─ Policy Gradient — more flexible parameterization
```

### Comparison Table

| Property | Value-Based (DQN) | Policy Gradient (PPO) |
|----------|-------------------|-----------------------|
| **Action space** | Discrete only | Discrete and continuous |
| **Policy type** | Deterministic (argmax) | Stochastic (distribution) |
| **Sample efficiency** | Higher (replay buffer) | Lower (on-policy) |
| **Stability** | Can be unstable | More stable (clipping) |
| **Hyperparameter sensitivity** | Moderate | Lower with PPO |
| **Implementation complexity** | Moderate | Moderate |
| **Convergence guarantees** | Q-learning converges (tabular) | Local optimum only |
| **Scalability** | Struggles with many actions | Handles well |

---

## Quick Reference

### Algorithm Family Tree

```
Policy Gradient Methods:
│
├─ REINFORCE (1992)
│   └─ + Baseline → REINFORCE with baseline
│
├─ Actor-Critic
│   ├─ A2C (synchronous) — Advantage Actor-Critic
│   ├─ A3C (asynchronous) — parallel workers
│   └─ GAE (2016) — Generalized Advantage Estimation
│
├─ Trust Region Methods
│   ├─ TRPO (2015) — Trust Region Policy Optimization
│   └─ PPO (2017) — Proximal Policy Optimization (simpler TRPO)
│
└─ Off-Policy Actor-Critic
    ├─ SAC (2018) — Soft Actor-Critic (max entropy + off-policy)
    ├─ TD3 (2018) — Twin Delayed DDPG
    └─ DDPG (2016) — Deep Deterministic Policy Gradient
```

### Essential Loss Functions

```python
# REINFORCE loss (Monte Carlo policy gradient)
loss = -(log_probs * returns).mean()

# Actor-Critic loss with advantage
policy_loss = -(log_probs * advantages.detach()).mean()
value_loss = F.mse_loss(predicted_values, target_returns)
entropy_bonus = -dist.entropy().mean()
total_loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_bonus

# PPO clipped loss
ratio = torch.exp(new_log_probs - old_log_probs)
clipped_ratio = torch.clamp(ratio, 1 - eps, 1 + eps)
ppo_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
```

---

## See Also

**Prerequisites**
- [RL Fundamentals](./rl_fundamentals.md) - MDP framework, value functions, Bellman equations, and advantage function definitions used throughout policy gradient methods
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop, optimizer setup, and gradient management

**Alternative Approaches**
- [Q-Learning and DQN](./q_learning_dqn.md) - Value-based methods that learn Q-functions instead of policies; compare tradeoffs for your problem

**Practical Implementation**
- [Gymnasium Environments](./gym_environments.md) - Setting up environments for policy gradient training, observation/action spaces
- [Optimization](../../deep-learning-core/reference/optimization.md) - Adam optimizer mechanics and learning rate scheduling used in PPO/A2C
