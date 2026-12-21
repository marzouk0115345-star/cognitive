"""Core DQN implementation for Gymnasium CartPole-v1."""
from __future__ import annotations
from collections import deque
import random
from typing import Deque, Tuple
import numpy as np
import torch
from torch import nn
import torch.optim as optim

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]

class ReplayBuffer:
    """Fixed-capacity FIFO replay memory with uniform random sampling."""
    def __init__(self, capacity: int, seed: int | None = None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.buffer: Deque[Transition] = deque(maxlen=self.capacity)
        self.rng = np.random.default_rng(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.asarray(state, dtype=np.float32).copy(),
            int(action), float(reward),
            np.asarray(next_state, dtype=np.float32).copy(),
            bool(done)
        ))

    def sample(self, batch_size: int):
        if batch_size <= 0 or batch_size > len(self.buffer):
            raise ValueError("batch_size must be between 1 and buffer length")
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states).astype(np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.stack(next_states).astype(np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    """Fully connected Q-network mapping a 4D state to action values."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dims=(128, 128)):
        super().__init__()
        layers = []
        previous = state_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.append(nn.Linear(previous, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    @torch.no_grad()
    def act(self, state, epsilon=0.0, device="cpu"):
        if random.random() < epsilon:
            return random.randrange(self.network[-1].out_features)
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(self(state_tensor).argmax(dim=1).item())


def train_batch(q_network, target_network, optimizer, replay_buffer,
                batch_size=64, gamma=0.99, device="cpu"):
    """One Double-free vanilla DQN Bellman update (target-network max)."""
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

    current_q = q_network(states).gather(1, actions)
    with torch.no_grad():
        next_q = target_network(next_states).max(dim=1, keepdim=True).values
        target_q = rewards + gamma * next_q * (1.0 - dones)

    loss = nn.functional.smooth_l1_loss(current_q, target_q)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()
    return float(loss.item())


def evaluate_agent(env, q_network, episodes=10, device="cpu", seed=None):
    """Greedy evaluation: epsilon=0, no gradient updates."""
    scores = []
    for ep in range(episodes):
        reset_seed = None if seed is None else seed + ep
        state, _ = env.reset(seed=reset_seed)
        total, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0, device=device)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
        scores.append(total)
    return float(np.mean(scores)), scores


def train_dqn(env, eval_env=None, episodes=500, hidden_dims=(128, 128),
              learning_rate=1e-3, buffer_capacity=10000, batch_size=64,
              gamma=0.99, target_update_freq=10, epsilon_start=1.0,
              epsilon_end=0.01, epsilon_decay=200.0, seed=42,
              device=None, validation_every=50):
    """Train DQN and return model, histories, and config."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    q_network = DQN(state_dim, action_dim, hidden_dims).to(device)
    target_network = DQN(state_dim, action_dim, hidden_dims).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()
    optimizer = optim.Adam(q_network.parameters(), lr=learning_rate)
    replay_buffer = ReplayBuffer(buffer_capacity, seed=seed)

    train_rewards, validation_rewards, losses, epsilons = [], [], [], []
    for episode in range(episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)
        state, _ = env.reset(seed=seed + episode)
        total_reward, terminated, truncated = 0.0, False, False
        episode_losses = []
        while not (terminated or truncated):
            action = q_network.act(state, epsilon=epsilon, device=device)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay_buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if len(replay_buffer) >= batch_size:
                episode_losses.append(train_batch(
                    q_network, target_network, optimizer, replay_buffer,
                    batch_size=batch_size, gamma=gamma, device=device
                ))
        if (episode + 1) % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())
        train_rewards.append(total_reward)
        epsilons.append(float(epsilon))
        if episode_losses:
            losses.extend(episode_losses)
        if eval_env is not None and ((episode + 1) % validation_every == 0 or episode == 0):
            mean_val, _ = evaluate_agent(eval_env, q_network, episodes=5,
                                         device=device, seed=100000 + episode)
            validation_rewards.append((episode + 1, mean_val))
            print(f"Episode {episode + 1:4d}/{episodes} | "
                  f"train={total_reward:6.1f} | val={mean_val:6.1f} | "
                  f"epsilon={epsilon:.3f}")
    config = {
        "state_dim": state_dim, "action_dim": action_dim,
        "hidden_dims": list(hidden_dims), "learning_rate": learning_rate,
        "buffer_capacity": buffer_capacity, "batch_size": batch_size,
        "gamma": gamma, "target_update_freq": target_update_freq,
        "epsilon_start": epsilon_start, "epsilon_end": epsilon_end,
        "epsilon_decay": epsilon_decay, "episodes": episodes,
        "seed": seed, "device": device
    }
    return q_network, train_rewards, validation_rewards, losses, epsilons, config
