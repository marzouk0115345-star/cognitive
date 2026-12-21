"""Stage 1: inspect CartPole-v1 and measure a random-policy baseline."""
import os, csv
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

os.makedirs("outputs", exist_ok=True)
env = gym.make("CartPole-v1")
print("Observation space:", env.observation_space)
print("State shape:", env.observation_space.shape)
print("Action space:", env.action_space)
print("Action count:", env.action_space.n)
print("Maximum episode steps:", env.spec.max_episode_steps)
print("State order: [cart position, cart velocity, pole angle, pole angular velocity]")
print("Termination limits: cart position ±2.4; pole angle approximately ±12 degrees.")

def run_random_agent(env, episodes=10, seed=42):
    rewards = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            action = env.action_space.sample()
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
        rewards.append(total)
        print(f"Episode {episode + 1}: reward={total:.0f}")
    return rewards

rewards = run_random_agent(env, episodes=10)
print(f"Average random reward: {np.mean(rewards):.2f}")
with open("outputs/baseline_rewards.csv", "w", newline="") as f:
    writer = csv.writer(f); writer.writerow(["episode", "reward"])
    writer.writerows(enumerate(rewards, start=1))
plt.figure(figsize=(8, 5))
plt.hist(rewards, bins=8, edgecolor="black")
plt.xlabel("Episode reward (timesteps)")
plt.ylabel("Frequency")
plt.title("Random Agent Baseline — CartPole-v1")
plt.tight_layout()
plt.savefig("outputs/baseline_histogram.png", dpi=160)
plt.show()
env.close()
