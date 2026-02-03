# Reinforcement Learning Fundamentals

> Theoretical foundations of RL: Markov Decision Processes, value functions, Bellman equations, and core learning paradigms.

## Table of Contents

1. [The RL Problem](#the-rl-problem)
2. [Markov Decision Process (MDP)](#markov-decision-process-mdp)
3. [Policies](#policies)
4. [Value Functions](#value-functions)
5. [Bellman Equations](#bellman-equations)
6. [Optimal Policy and Optimality](#optimal-policy-and-optimality)
7. [Discount Factor Gamma](#discount-factor-gamma)
8. [Model-Based vs Model-Free](#model-based-vs-model-free)
9. [On-Policy vs Off-Policy](#on-policy-vs-off-policy)
10. [Temporal Difference Learning](#temporal-difference-learning)
11. [Monte Carlo vs TD Comparison](#monte-carlo-vs-td-comparison)
12. [Quick Reference](#quick-reference)

---

## The RL Problem

### Agent-Environment Interaction

```
The RL Loop:
                 action a_t
    Agent ─────────────────────► Environment
      ▲                              │
      │   state s_{t+1}, reward r_t  │
      └──────────────────────────────┘

At each time step t:
1. Agent observes state s_t
2. Agent selects action a_t according to policy π
3. Environment transitions to s_{t+1}
4. Agent receives reward r_t
5. Repeat
```

### What Makes RL Different

| Paradigm | Signal | Data |
|----------|--------|------|
| **Supervised Learning** | Correct label for every input | Fixed dataset (i.i.d.) |
| **Unsupervised Learning** | No labels at all | Fixed dataset (i.i.d.) |
| **Reinforcement Learning** | Sparse scalar reward | Agent generates its own data (sequential, correlated) |

**Key challenges in RL:**
- **Credit assignment**: Which past actions caused the current reward?
- **Exploration vs exploitation**: Try new things or stick with what works?
- **Non-stationarity**: The data distribution changes as the policy improves.

---

## Markov Decision Process (MDP)

### Formal Definition

An MDP is a tuple **(S, A, P, R, gamma)** where:

```
S     = State space (set of all possible states)
A     = Action space (set of all possible actions)
P     = Transition function P(s'|s, a) — probability of reaching s' from s via action a
R     = Reward function R(s, a, s') — immediate reward for transition
gamma = Discount factor in [0, 1)
```

### The Markov Property

```
The CRITICAL assumption:
    P(s_{t+1} | s_t, a_t) = P(s_{t+1} | s_0, a_0, s_1, a_1, ..., s_t, a_t)

The future depends ONLY on the current state, not the history.

Implication: The state must contain ALL information needed for decision-making.
```

### MDP Example: Grid World

```python
import numpy as np

# Simple 4x4 Grid World MDP
n_states = 16       # 4x4 grid positions
n_actions = 4       # up, down, left, right

# Transition matrix: P[s, a, s'] = probability
P = np.zeros((n_states, n_actions, n_states))

# Reward function: R[s, a] = immediate reward
R = np.zeros((n_states, n_actions))
R[15, :] = 1.0   # Goal state (bottom-right) gives reward +1

gamma = 0.99       # Discount factor

# Define transitions (deterministic for simplicity)
# Action 0=up, 1=down, 2=left, 3=right
for s in range(n_states):
    row, col = s // 4, s % 4
    for a in range(n_actions):
        if a == 0:   next_row, next_col = max(row - 1, 0), col        # up
        elif a == 1: next_row, next_col = min(row + 1, 3), col        # down
        elif a == 2: next_row, next_col = row, max(col - 1, 0)        # left
        else:        next_row, next_col = row, min(col + 1, 3)        # right
        next_s = next_row * 4 + next_col
        P[s, a, next_s] = 1.0  # Deterministic transitions
```

---

## Policies

### Deterministic vs Stochastic

```
Policy π maps states to actions:

Deterministic:  π(s) = a                (one action per state)
Stochastic:     π(a|s) = P(a_t = a | s_t = s)   (probability distribution over actions)
```

```python
import torch
import torch.nn as nn

# Deterministic policy (table lookup)
# For each state, store the chosen action
policy_table = {0: 1, 1: 3, 2: 1, 3: 2}  # state -> action

def deterministic_policy(state):
    return policy_table[state]

# Stochastic policy (neural network)
class StochasticPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)  # Output probabilities over actions
        )

    def forward(self, state):
        return self.network(state)  # Returns π(a|s) for all a

    def sample_action(self, state):
        probs = self.forward(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob

# Usage
policy = StochasticPolicy(state_dim=4, action_dim=2)
state = torch.randn(1, 4)
action, log_prob = policy.sample_action(state)
```

---

## Value Functions

### State-Value Function V(s)

```
V^π(s) = E_π[G_t | s_t = s]

"Expected total discounted return starting from state s, following policy π"

Where the return G_t is:
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
    = Σ_{k=0}^{∞} gamma^k * r_{t+k}
```

### Action-Value Function Q(s, a)

```
Q^π(s, a) = E_π[G_t | s_t = s, a_t = a]

"Expected total discounted return starting from state s,
 taking action a, then following policy π"

Relationship:
V^π(s) = Σ_a π(a|s) * Q^π(s, a)
        = Expected Q over the policy's action distribution
```

### Advantage Function A(s, a)

```
A^π(s, a) = Q^π(s, a) - V^π(s)

"How much BETTER is action a compared to the average action in state s?"

Properties:
- A > 0: action a is better than average
- A < 0: action a is worse than average
- Σ_a π(a|s) * A^π(s, a) = 0 (advantages average to zero)
```

---

## Bellman Equations

### Bellman Expectation Equation (for a given policy)

```
For V:
  V^π(s) = Σ_a π(a|s) * [R(s,a) + gamma * Σ_{s'} P(s'|s,a) * V^π(s')]

For Q:
  Q^π(s,a) = R(s,a) + gamma * Σ_{s'} P(s'|s,a) * Σ_{a'} π(a'|s') * Q^π(s',a')

Intuition: "Value now = immediate reward + discounted future value"
```

### Bellman Optimality Equation

```
For V*:
  V*(s) = max_a [R(s,a) + gamma * Σ_{s'} P(s'|s,a) * V*(s')]

For Q*:
  Q*(s,a) = R(s,a) + gamma * Σ_{s'} P(s'|s,a) * max_{a'} Q*(s',a')

Key difference: Uses MAX instead of expectation over policy.
The optimal policy always picks the best action.
```

### Value Iteration (Model-Based)

```python
def value_iteration(P, R, gamma, n_states, n_actions, theta=1e-6):
    """
    Compute optimal value function V* using Bellman optimality equation.
    Requires known P and R (model-based).
    """
    V = np.zeros(n_states)

    while True:
        delta = 0
        for s in range(n_states):
            v_old = V[s]
            # Bellman optimality update
            action_values = []
            for a in range(n_actions):
                q_sa = R[s, a] + gamma * np.sum(P[s, a, :] * V)
                action_values.append(q_sa)
            V[s] = max(action_values)
            delta = max(delta, abs(v_old - V[s]))

        if delta < theta:
            break

    # Extract optimal policy from V*
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        action_values = []
        for a in range(n_actions):
            q_sa = R[s, a] + gamma * np.sum(P[s, a, :] * V)
            action_values.append(q_sa)
        policy[s] = np.argmax(action_values)

    return V, policy

V_star, optimal_policy = value_iteration(P, R, gamma, n_states, n_actions)
print(f"Optimal V:\n{V_star.reshape(4, 4).round(2)}")
print(f"Optimal policy:\n{optimal_policy.reshape(4, 4)}")
```

---

## Optimal Policy and Optimality

```
Optimal policy π* satisfies:

  V^{π*}(s) >= V^π(s)  for ALL states s and ALL policies π

There always exists at least one deterministic optimal policy.

Extracting π* from Q*:
  π*(s) = argmax_a Q*(s, a)
```

---

## Discount Factor Gamma

### Intuition

```
gamma controls how far into the future the agent "cares":

gamma = 0.0  →  Completely myopic (only immediate reward)
gamma = 0.5  →  Reward 10 steps away is worth 0.5^10 ≈ 0.001
gamma = 0.9  →  Reward 10 steps away is worth 0.9^10 ≈ 0.349
gamma = 0.99 →  Reward 10 steps away is worth 0.99^10 ≈ 0.904
gamma = 1.0  →  No discounting (can diverge for infinite horizons!)
```

### Practical Guidelines

| Task Type | Typical gamma | Reason |
|-----------|---------------|--------|
| Short episodes (CartPole) | 0.99 | Moderate future consideration |
| Long episodes (Atari) | 0.99 | Standard default |
| Dense rewards | 0.95 - 0.99 | Can afford shorter horizon |
| Sparse rewards | 0.99 - 0.999 | Must propagate reward far back |
| Continuing tasks | 0.99 | Prevents value divergence |

---

## Model-Based vs Model-Free

```
Decision: Do you know (or learn) the environment dynamics P(s'|s,a)?

├─ Model-Based: YES — have access to P and R
│   ├─ Can plan ahead (simulate trajectories)
│   ├─ More sample efficient
│   ├─ Examples: Value Iteration, MCTS, MuZero, Dreamer
│   └─ Downside: Model errors compound
│
└─ Model-Free: NO — learn directly from interaction
    ├─ No transition model needed
    ├─ Simpler to implement
    ├─ Examples: Q-Learning, SARSA, PPO, SAC
    └─ Downside: Requires more samples (less efficient)
```

---

## On-Policy vs Off-Policy

```
On-Policy:  Learn about the SAME policy that generates the data
            π_behavior = π_target
            Example: SARSA, A2C, PPO

Off-Policy: Learn about a DIFFERENT policy than the one generating data
            π_behavior ≠ π_target
            Example: Q-Learning, DQN, SAC

Why off-policy is powerful:
- Can learn from replay buffers (past experience)
- Can learn from expert demonstrations
- Can learn the optimal policy while exploring with a different policy
```

```python
# SARSA (On-Policy): Uses action actually taken by current policy
# Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s', a') - Q(s,a)]
#                                            ^^^ a' from CURRENT policy

# Q-Learning (Off-Policy): Uses best possible action (greedy)
# Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s,a)]
#                                          ^^^^^^ BEST action regardless of policy
```

---

## Temporal Difference Learning

### TD(0) — The Core Idea

```
Instead of waiting for the episode to end (Monte Carlo),
update after EVERY step using a bootstrapped estimate:

TD Target:  r_t + gamma * V(s_{t+1})
TD Error:   delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

Update rule:
  V(s_t) <- V(s_t) + alpha * delta_t

"Adjust your estimate using the difference between
 what you predicted and what you got + what you now predict"
```

```python
def td_zero(env, policy, alpha=0.1, gamma=0.99, episodes=1000):
    """
    TD(0) for estimating V^pi (state-value function under a given policy).
    """
    V = np.zeros(env.observation_space.n)  # Initialize values

    for ep in range(episodes):
        state, _ = env.reset()
        done = False

        while not done:
            action = policy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # TD update
            td_target = reward + gamma * V[next_state] * (1 - done)
            td_error = td_target - V[state]
            V[state] += alpha * td_error

            state = next_state

    return V
```

### TD(n) — Multi-Step Returns

```
n-step return:
  G_t^{(n)} = r_t + gamma*r_{t+1} + ... + gamma^{n-1}*r_{t+n-1} + gamma^n * V(s_{t+n})

TD(0):  G_t = r_t + gamma * V(s_{t+1})                    (1-step bootstrap)
TD(1):  G_t = r_t + gamma*r_{t+1} + gamma^2 * V(s_{t+2})  (2-step bootstrap)
TD(∞):  G_t = r_t + gamma*r_{t+1} + gamma^2*r_{t+2} + ... (Monte Carlo, no bootstrap)

More steps = less bias, more variance
Fewer steps = more bias, less variance
```

---

## Monte Carlo vs TD Comparison

| Property | Monte Carlo | TD(0) |
|----------|-------------|-------|
| **Update timing** | End of episode | Every step |
| **Bootstraps?** | No (uses actual returns) | Yes (estimates future with V) |
| **Bias** | Unbiased | Biased (bootstrap) |
| **Variance** | High (full trajectory) | Low (single-step) |
| **Works for continuing tasks?** | No (needs episode end) | Yes |
| **Requires Markov property?** | No | Yes |
| **Sample efficiency** | Lower | Higher |
| **Sensitivity to initial V** | None | Sensitive |

### Monte Carlo Update

```python
def monte_carlo_v(env, policy, gamma=0.99, episodes=1000):
    """
    First-visit MC for estimating V^pi.
    Must wait until episode ends to compute returns.
    """
    V = np.zeros(env.observation_space.n)
    returns = {s: [] for s in range(env.observation_space.n)}

    for ep in range(episodes):
        # Generate full episode
        episode = []
        state, _ = env.reset()
        done = False
        while not done:
            action = policy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode.append((state, action, reward))
            state = next_state

        # Compute returns backwards
        G = 0
        visited = set()
        for state, action, reward in reversed(episode):
            G = reward + gamma * G
            if state not in visited:  # First-visit
                visited.add(state)
                returns[state].append(G)
                V[state] = np.mean(returns[state])

    return V
```

---

## Quick Reference

### RL Taxonomy Decision Tree

```
Problem: Which RL algorithm family to use?
│
├─ Do you have a model of the environment?
│   ├─ YES → Model-Based (Value Iteration, MCTS, Dreamer)
│   └─ NO  → Model-Free (continue below)
│
├─ Is the action space discrete or continuous?
│   ├─ DISCRETE → Value-based methods work well (Q-Learning, DQN)
│   └─ CONTINUOUS → Policy gradient methods (PPO, SAC)
│
└─ Can you replay old experience?
    ├─ YES → Off-policy (DQN, SAC) — more sample efficient
    └─ NO  → On-policy (PPO, A2C) — simpler, more stable
```

### Essential Equations Cheat Sheet

```
Return:         G_t = Σ gamma^k * r_{t+k}
V(s):           E[G_t | s_t = s]
Q(s,a):         E[G_t | s_t = s, a_t = a]
A(s,a):         Q(s,a) - V(s)
Bellman V:      V(s) = Σ_a π(a|s) [R + gamma Σ P(s') V(s')]
Bellman Q:      Q(s,a) = R + gamma Σ P(s') max_a' Q(s',a')
TD Error:       delta = r + gamma V(s') - V(s)
```

---

## See Also

**Building On These Foundations**
- [Q-Learning and DQN](./q_learning_dqn.md) - Value-based methods that implement Q-function learning from tabular to deep networks
- [Policy Gradient Methods](./policy_gradient.md) - REINFORCE, Actor-Critic, and PPO that directly optimize the policy

**Practical Implementation**
- [Gymnasium Environments](./gym_environments.md) - Setting up RL environments, observation/action spaces, and training loops

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Neural network training basics (gradient descent, loss, backpropagation) used in deep RL
- [Optimization](../../deep-learning-core/reference/optimization.md) - Optimizer mechanics (Adam, SGD) used in policy and value network training
