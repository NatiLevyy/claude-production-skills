# Gymnasium Environments Guide

> Practical guide to Gymnasium (formerly OpenAI Gym): built-in environments, custom environments, wrappers, and training infrastructure.

## Table of Contents

1. [Installation and Setup](#installation-and-setup)
2. [Core API](#core-api)
3. [Built-In Environments](#built-in-environments)
4. [Observation and Action Spaces](#observation-and-action-spaces)
5. [Creating Custom Environments](#creating-custom-environments)
6. [Wrappers](#wrappers)
7. [Vectorized Environments](#vectorized-environments)
8. [Reward Shaping](#reward-shaping)
9. [Environment Debugging](#environment-debugging)
10. [Quick Reference](#quick-reference)

---

## Installation and Setup

### Installing Gymnasium

```bash
# Core installation
pip install gymnasium

# With specific environment suites
pip install gymnasium[classic-control]   # CartPole, MountainCar, Pendulum
pip install gymnasium[box2d]             # LunarLander, BipedalWalker
pip install gymnasium[atari]             # Atari games (Pong, Breakout, etc.)
pip install gymnasium[accept-rom-license]  # Required for Atari ROMs
pip install gymnasium[mujoco]            # Physics simulation (requires MuJoCo)

# Install everything
pip install gymnasium[all]
```

### Basic Usage Pattern

```python
import gymnasium as gym

# Create environment
env = gym.make("CartPole-v1", render_mode="human")  # "human" for visual, None for speed

# The standard RL loop
state, info = env.reset(seed=42)  # Always set seed for reproducibility

for step in range(1000):
    action = env.action_space.sample()  # Random action (replace with policy)
    next_state, reward, terminated, truncated, info = env.step(action)

    # terminated: episode ended naturally (e.g., pole fell)
    # truncated:  episode ended by time limit (e.g., 500 steps reached)
    done = terminated or truncated

    if done:
        state, info = env.reset()
    else:
        state = next_state

env.close()  # Always close to free resources
```

---

## Core API

### The 5 Essential Methods

```
env = gym.make(id)          # Create environment
state, info = env.reset()   # Reset to initial state, get first observation
next_state, reward, terminated, truncated, info = env.step(action)  # Take action
env.render()                # Display current state (if render_mode set)
env.close()                 # Clean up resources
```

### Return Values from step()

| Return | Type | Description |
|--------|------|-------------|
| `next_state` | ndarray | New observation after taking action |
| `reward` | float | Scalar reward signal |
| `terminated` | bool | True if episode ended due to environment rules |
| `truncated` | bool | True if episode ended due to time limit |
| `info` | dict | Extra diagnostic info (environment-specific) |

### Critical Distinction: terminated vs truncated

```python
# IMPORTANT for bootstrapping in TD learning!
next_state, reward, terminated, truncated, info = env.step(action)

if terminated:
    # Natural end (pole fell, goal reached, agent died)
    # V(s_terminal) = 0 — do NOT bootstrap
    target = reward

elif truncated:
    # Time limit reached, but episode could have continued
    # V(s) != 0 — you SHOULD bootstrap
    target = reward + gamma * V(next_state)

else:
    # Normal step
    target = reward + gamma * V(next_state)

# Shorthand for value computation:
# bootstrap = reward + gamma * V(next_state) * (1 - terminated)
# Note: use terminated only, NOT (terminated or truncated)
```

---

## Built-In Environments

### Classic Control (Great for Learning)

```python
# CartPole: Balance a pole on a cart
env = gym.make("CartPole-v1")
# State: [cart_pos, cart_vel, pole_angle, pole_angular_vel]  (4,)
# Actions: 0=push_left, 1=push_right  (Discrete(2))
# Reward: +1 per step (max 500)
# Solved: avg reward >= 475 over 100 episodes

# MountainCar: Drive up a hill
env = gym.make("MountainCar-v0")
# State: [position, velocity]  (2,)
# Actions: 0=left, 1=nothing, 2=right  (Discrete(3))
# Reward: -1 per step (sparse reward — hard to solve!)
# Solved: avg reward >= -110 over 100 episodes

# Pendulum: Swing up and balance (continuous control)
env = gym.make("Pendulum-v1")
# State: [cos(angle), sin(angle), angular_vel]  (3,)
# Actions: torque in [-2.0, 2.0]  (Box(1,))
# Reward: -(angle^2 + 0.1*vel^2 + 0.001*torque^2)
```

### Box2D Environments

```python
# LunarLander: Land a spacecraft (discrete)
env = gym.make("LunarLander-v3")
# State: [x, y, vx, vy, angle, angular_vel, leg1_contact, leg2_contact]  (8,)
# Actions: 0=nothing, 1=left_engine, 2=main_engine, 3=right_engine
# Reward: shaped reward (landing pad bonus, crash penalty, fuel cost)
# Solved: avg reward >= 200 over 100 episodes

# LunarLander continuous version
env = gym.make("LunarLander-v3", continuous=True)
# Actions: [main_engine, lateral_engine]  (Box(2,))

# BipedalWalker: Walk on terrain
env = gym.make("BipedalWalker-v3")
# State: hull angle/vel, joint angles/velocities, lidar  (24,)
# Actions: hip/knee torques  (Box(4,))
```

### Atari Environments

```python
# Atari games (pixel-based observations)
env = gym.make("ALE/Breakout-v5")
# State: RGB image (210, 160, 3) — needs preprocessing!
# Actions: game-specific (typically 4-18 discrete actions)

# Common Atari preprocessing pipeline:
# 1. Grayscale + resize to 84x84
# 2. Stack 4 frames (motion information)
# 3. Skip frames (action repeat)
# 4. Clip rewards to [-1, 0, +1]

# Popular Atari benchmarks:
# "ALE/Pong-v5"      — Simple, fast to solve
# "ALE/Breakout-v5"  — Classic DQN benchmark
# "ALE/SpaceInvaders-v5"
# "ALE/Seaquest-v5"  — Exploration challenge
```

### MuJoCo Environments (Physics)

```python
# High-dimensional continuous control
env = gym.make("HalfCheetah-v5")
# State: positions + velocities (17,)
# Actions: joint torques (6,) — Box(6,)

# Other popular MuJoCo environments:
# "Hopper-v5"       — 1-leg hopping
# "Walker2d-v5"     — 2-leg walking
# "Ant-v5"          — 4-leg locomotion
# "Humanoid-v5"     — Full humanoid (high-dimensional)
```

---

## Observation and Action Spaces

### Space Types

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Discrete: single integer from {0, 1, ..., n-1}
space = spaces.Discrete(4)
sample = space.sample()    # e.g., 2
print(space.n)             # 4

# Box: continuous values in [low, high]
space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
sample = space.sample()    # e.g., array([0.12, -0.85, 0.43])
print(space.shape)         # (3,)

# MultiBinary: vector of 0/1 values
space = spaces.MultiBinary(5)
sample = space.sample()    # e.g., array([0, 1, 1, 0, 1])

# MultiDiscrete: multiple discrete variables
space = spaces.MultiDiscrete([3, 4, 2])  # 3 variables with different ranges
sample = space.sample()    # e.g., array([2, 0, 1])

# Dict: named sub-spaces (for complex observations)
space = spaces.Dict({
    "position": spaces.Box(low=-10, high=10, shape=(2,)),
    "velocity": spaces.Box(low=-5, high=5, shape=(2,)),
    "inventory": spaces.Discrete(10)
})

# Tuple: ordered sub-spaces
space = spaces.Tuple((spaces.Discrete(3), spaces.Box(0, 1, shape=(2,))))
```

### Inspecting Environment Spaces

```python
env = gym.make("LunarLander-v3")

# Observation space
print(f"Obs space: {env.observation_space}")
# Box(-inf, inf, (8,), float32)
print(f"Obs shape: {env.observation_space.shape}")
# (8,)
print(f"Obs sample: {env.observation_space.sample()}")

# Action space
print(f"Action space: {env.action_space}")
# Discrete(4)
print(f"N actions: {env.action_space.n}")
# 4

# Check if action is valid
print(env.action_space.contains(2))  # True
print(env.action_space.contains(5))  # False
```

---

## Creating Custom Environments

### Template

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class GridWorldEnv(gym.Env):
    """
    Custom grid world environment.
    Agent navigates a grid to reach a goal while avoiding obstacles.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, size=5, render_mode=None):
        super().__init__()
        self.size = size
        self.render_mode = render_mode

        # Define observation and action spaces (REQUIRED)
        self.observation_space = spaces.Dict({
            "agent": spaces.Box(0, size - 1, shape=(2,), dtype=int),
            "target": spaces.Box(0, size - 1, shape=(2,), dtype=int),
        })
        self.action_space = spaces.Discrete(4)  # up, right, down, left

        # Action mapping
        self._action_to_direction = {
            0: np.array([0, 1]),   # up
            1: np.array([1, 0]),   # right
            2: np.array([0, -1]),  # down
            3: np.array([-1, 0])   # left
        }

    def reset(self, seed=None, options=None):
        """Reset environment to initial state. MUST return (obs, info)."""
        super().reset(seed=seed)  # Seed the RNG

        # Randomize agent and target positions
        self._agent_pos = self.np_random.integers(0, self.size, size=2)
        self._target_pos = self.np_random.integers(0, self.size, size=2)

        # Ensure they are not in the same position
        while np.array_equal(self._agent_pos, self._target_pos):
            self._target_pos = self.np_random.integers(0, self.size, size=2)

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def step(self, action):
        """Execute action. MUST return (obs, reward, terminated, truncated, info)."""
        direction = self._action_to_direction[action]
        self._agent_pos = np.clip(
            self._agent_pos + direction, 0, self.size - 1
        )

        # Check if target reached
        terminated = np.array_equal(self._agent_pos, self._target_pos)
        reward = 1.0 if terminated else -0.01  # Small step penalty
        truncated = False  # Let TimeLimit wrapper handle this

        observation = self._get_obs()
        info = self._get_info()
        return observation, reward, terminated, truncated, info

    def _get_obs(self):
        return {
            "agent": self._agent_pos.copy(),
            "target": self._target_pos.copy()
        }

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._agent_pos - self._target_pos, ord=1
            )
        }

    def render(self):
        """Optional: visualize the environment."""
        if self.render_mode == "human":
            grid = np.full((self.size, self.size), ".", dtype=str)
            grid[self._target_pos[1], self._target_pos[0]] = "T"
            grid[self._agent_pos[1], self._agent_pos[0]] = "A"
            print("\n".join(" ".join(row) for row in grid))
            print()
```

### Registering Custom Environments

```python
# Register so you can use gym.make()
gym.register(
    id="GridWorld-v0",
    entry_point="my_envs.grid_world:GridWorldEnv",  # module:class
    max_episode_steps=100,  # Auto-adds TimeLimit wrapper
)

# Now use like any other environment
env = gym.make("GridWorld-v0", size=7)
state, info = env.reset()
```

### Flat Observation Version (Simpler for Neural Networks)

```python
class FlatGridWorldEnv(gym.Env):
    """Grid world with flat observation vector (easier for NNs)."""

    def __init__(self, size=5):
        super().__init__()
        self.size = size
        # Flat observation: [agent_x, agent_y, target_x, target_y]
        self.observation_space = spaces.Box(
            low=0, high=size - 1, shape=(4,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

    def _get_obs(self):
        return np.concatenate([
            self._agent_pos, self._target_pos
        ]).astype(np.float32)

    # ... rest same as above
```

---

## Wrappers

### What Are Wrappers?

```
Wrappers modify environment behavior WITHOUT changing the underlying env.
They follow the decorator pattern: wrap around existing environments.

env = gym.make("CartPole-v1")
env = SomeWrapper(env)         # Modifies behavior
env = AnotherWrapper(env)      # Stacks on top

Types:
├─ ObservationWrapper: Transform observations
├─ ActionWrapper: Transform actions
├─ RewardWrapper: Transform rewards
└─ Wrapper: Full control (all of the above)
```

### Built-In Wrappers

```python
import gymnasium as gym
from gymnasium.wrappers import (
    TimeLimit,
    FlattenObservation,
    NormalizeObservation,
    NormalizeReward,
    TransformObservation,
    FrameStack,
    RecordVideo,
    RecordEpisodeStatistics,
)

# TimeLimit: Auto-truncate after N steps
env = gym.make("CartPole-v1")  # Already has TimeLimit(500) built in
env = TimeLimit(env, max_episode_steps=200)  # Override to 200

# FlattenObservation: Convert Dict/Tuple obs to flat vector
env = FlattenObservation(env)

# NormalizeObservation: Running mean/std normalization
env = NormalizeObservation(env)  # Obs become ~N(0,1)

# NormalizeReward: Running reward normalization
env = NormalizeReward(env, gamma=0.99)

# TransformObservation: Custom observation transform
env = TransformObservation(
    env,
    lambda obs: obs / 255.0  # Normalize pixel values
)

# RecordEpisodeStatistics: Track episode returns and lengths
env = RecordEpisodeStatistics(env)
# After episode ends, info contains:
# info["episode"]["r"] = total return
# info["episode"]["l"] = episode length

# RecordVideo: Save videos of episodes
env = RecordVideo(env, video_folder="./videos", episode_trigger=lambda ep: ep % 100 == 0)
```

### Atari Preprocessing Stack

```python
from gymnasium.wrappers import (
    AtariPreprocessing,
    FrameStack,
)

def make_atari_env(env_id, render_mode=None):
    """Standard Atari preprocessing pipeline."""
    env = gym.make(env_id, render_mode=render_mode)

    # AtariPreprocessing handles:
    # - NoOp reset (random initial frames)
    # - Frame skipping (action repeat)
    # - Grayscale conversion
    # - Resize to 84x84
    # - Fire on reset (for games that require it)
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=True,  # Treat life loss as episode end
        grayscale_obs=True
    )

    # Stack 4 frames for temporal information
    env = FrameStack(env, num_stack=4)
    # Observation shape: (4, 84, 84)

    return env

env = make_atari_env("ALE/Breakout-v5")
```

### Writing Custom Wrappers

```python
class ClipRewardWrapper(gym.RewardWrapper):
    """Clip rewards to [-1, 0, +1]."""
    def reward(self, reward):
        return np.sign(reward)

class SkipFrameWrapper(gym.Wrapper):
    """Repeat each action for N frames, accumulate reward."""
    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info
```

---

## Vectorized Environments

### Running Multiple Environments in Parallel

```python
import gymnasium as gym

# SyncVectorEnv: sequential (easier to debug)
envs = gym.make_vec("CartPole-v1", num_envs=4, vectorization_mode="sync")

# AsyncVectorEnv: parallel subprocesses (faster)
envs = gym.make_vec("CartPole-v1", num_envs=8, vectorization_mode="async")

# Reset all environments
states, infos = envs.reset(seed=42)
print(f"States shape: {states.shape}")  # (num_envs, obs_dim)

# Step all environments simultaneously
actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
next_states, rewards, terminateds, truncateds, infos = envs.step(actions)
# All returns have shape (num_envs, ...) — batched!

envs.close()
```

### Vectorized Environment with PPO

```python
def make_env(env_id, idx, seed):
    """Factory function for creating environments."""
    def _init():
        env = gym.make(env_id)
        env = RecordEpisodeStatistics(env)
        env.reset(seed=seed + idx)
        return env
    return _init

# Create vectorized environment
num_envs = 8
envs = gym.vector.SyncVectorEnv(
    [make_env("CartPole-v1", i, seed=42) for i in range(num_envs)]
)

# Collect rollouts from all environments at once
states, _ = envs.reset()
for step in range(rollout_steps):
    # Policy processes all envs in one forward pass (batched)
    states_tensor = torch.FloatTensor(states)
    with torch.no_grad():
        actions = policy(states_tensor)  # (num_envs, action_dim)

    # All envs step simultaneously
    next_states, rewards, terminateds, truncateds, infos = envs.step(actions.numpy())
    # Store transitions for all envs...
    states = next_states
```

---

## Reward Shaping

### Principles

```
Reward shaping modifies the reward function to guide learning.

Rules of thumb:
1. Shaped reward should preserve the optimal policy
2. Dense rewards learn faster than sparse rewards
3. Potential-based shaping is provably safe: F(s,s') = gamma*phi(s') - phi(s)
4. Avoid reward hacking (agent exploits the reward without solving the task)

Common patterns:
├─ Distance-based: reward = -distance_to_goal
├─ Progress-based: reward = old_distance - new_distance
├─ Time penalty:   reward = -0.01 per step (encourages speed)
├─ Curriculum:     start easy, gradually increase difficulty
└─ Potential-based: provably does not change optimal policy
```

### Examples

```python
class ShapedRewardWrapper(gym.RewardWrapper):
    """Add distance-based reward shaping to any environment."""
    def __init__(self, env, shaping_weight=0.1):
        super().__init__(env)
        self.shaping_weight = shaping_weight
        self._prev_distance = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_distance = info.get("distance", 0)
        return obs, info

    def reward(self, reward):
        # This is called after step(), so we can access info
        return reward  # Override step() instead for access to info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        current_distance = info.get("distance", 0)

        # Progress-based shaping: reward for getting closer
        if self._prev_distance is not None:
            shaping = self.shaping_weight * (self._prev_distance - current_distance)
            reward += shaping

        self._prev_distance = current_distance
        return obs, reward, terminated, truncated, info
```

### Potential-Based Shaping (Theoretically Safe)

```python
def potential_based_shaping(old_state, new_state, gamma, potential_fn):
    """
    F(s, s') = gamma * phi(s') - phi(s)

    This is the ONLY form of reward shaping guaranteed to preserve
    the optimal policy in MDPs (Ng, Harada, Russell 1999).
    """
    return gamma * potential_fn(new_state) - potential_fn(old_state)

# Example potential function: negative distance to goal
def potential(state):
    goal = np.array([0.0, 0.0])
    return -np.linalg.norm(state[:2] - goal)
```

---

## Environment Debugging

### Sanity Checks for Custom Environments

```python
from gymnasium.utils.env_checker import check_env

# Automatic validation (catches common mistakes)
env = GridWorldEnv(size=5)
check_env(env)  # Raises errors for API violations

# Manual checks
def debug_environment(env, episodes=5, max_steps=100):
    """Run environment with random actions and print diagnostics."""
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    for ep in range(episodes):
        state, info = env.reset()
        print(f"\n--- Episode {ep+1} ---")
        print(f"Initial state: {state}")
        print(f"State dtype: {np.array(state).dtype}")
        print(f"State in obs space: {env.observation_space.contains(state)}")

        total_reward = 0
        for step in range(max_steps):
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, info = env.step(action)

            # Validate returns
            assert env.observation_space.contains(next_state), \
                f"Step {step}: obs {next_state} not in observation_space!"
            assert isinstance(reward, (int, float)), \
                f"Step {step}: reward must be scalar, got {type(reward)}"
            assert isinstance(terminated, bool), \
                f"Step {step}: terminated must be bool"
            assert isinstance(truncated, bool), \
                f"Step {step}: truncated must be bool"

            total_reward += reward

            if terminated or truncated:
                print(f"Episode ended at step {step+1}, "
                      f"total reward: {total_reward:.2f}, "
                      f"terminated: {terminated}, truncated: {truncated}")
                break

debug_environment(GridWorldEnv(size=5))
```

### Common Environment Bugs

| Bug | Symptom | Fix |
|-----|---------|-----|
| State not in observation_space | `check_env` fails | Ensure dtype and range match space definition |
| Forgetting to copy state | State changes retroactively | Use `.copy()` when returning arrays |
| Not handling done correctly | Agent learns from invalid transitions | Check terminated/truncated in training loop |
| Reward scale too large | Unstable training, exploding Q-values | Normalize or clip rewards |
| Missing reset after done | Environment in invalid state | Always reset when `terminated or truncated` |
| Deterministic without seed | Non-reproducible results | Use `self.np_random` in env, pass `seed` to reset |
| Info dict referencing arrays | Mutation between steps | Return copies in `_get_info()` |

### Monitoring Training with Wrappers

```python
def make_monitored_env(env_id):
    """Create environment with full monitoring."""
    env = gym.make(env_id)
    env = RecordEpisodeStatistics(env, buffer_length=100)

    return env

# During training, check statistics
env = make_monitored_env("CartPole-v1")
state, info = env.reset()

for step in range(10000):
    action = env.action_space.sample()
    state, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        # RecordEpisodeStatistics adds info at episode end
        if "episode" in info:
            ep_return = info["episode"]["r"]
            ep_length = info["episode"]["l"]
            print(f"Episode return: {ep_return:.1f}, length: {ep_length}")
        state, info = env.reset()
```

---

## Quick Reference

### Environment Selection Guide

```
Problem: Which environment for my RL experiment?
│
├─ Learning RL for the first time?
│   └─ CartPole-v1 (simple, fast, discrete)
│
├─ Testing a new discrete-action algorithm?
│   ├─ Simple: CartPole-v1, MountainCar-v0
│   ├─ Medium: LunarLander-v3
│   └─ Hard: ALE/Breakout-v5 (pixel-based)
│
├─ Testing a continuous-action algorithm?
│   ├─ Simple: Pendulum-v1
│   ├─ Medium: LunarLander-v3 (continuous=True)
│   └─ Hard: HalfCheetah-v5, Humanoid-v5
│
├─ Need sparse reward challenge?
│   └─ MountainCar-v0, FrozenLake-v1
│
└─ Need a custom task?
    └─ Subclass gym.Env (see template above)
```

### API Cheat Sheet

```python
# Create
env = gym.make("CartPole-v1", render_mode="human")

# Inspect
env.observation_space       # What observations look like
env.action_space            # What actions are available
env.spec                    # Environment specification
env.spec.max_episode_steps  # Episode length limit

# Interact
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(action)

# Vectorized
envs = gym.make_vec("CartPole-v1", num_envs=8)
obs, infos = envs.reset()
obs, rewards, terms, truncs, infos = envs.step(actions)

# Wrappers
env = NormalizeObservation(env)
env = NormalizeReward(env)
env = RecordEpisodeStatistics(env)
env = FrameStack(env, num_stack=4)
```

---

## See Also

**Using Environments for Training**
- [Q-Learning and DQN](./q_learning_dqn.md) - DQN training loop with CartPole and Atari environments
- [Policy Gradient Methods](./policy_gradient.md) - PPO and REINFORCE training with Gymnasium environments

**Theoretical Background**
- [RL Fundamentals](./rl_fundamentals.md) - MDP definition (states, actions, rewards, transitions) that Gymnasium environments implement

**PyTorch Integration**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loops and data handling patterns applicable to RL training
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory management for batched environment processing
