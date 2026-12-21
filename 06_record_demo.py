
import os
import torch
import gymnasium as gym
import imageio.v2 as imageio

from dqn_cartpole import DQN


def main():
    model_path = "outputs/final_evaluation/Config_3.pt"
    output_path = "outputs/final_evaluation/Config_3_demo.gif"

    os.makedirs("outputs/final_evaluation", exist_ok=True)

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    model = DQN(
        state_dim=4,
        action_dim=2,
        hidden_dims=(64, 64)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    env = gym.make(
        "CartPole-v1",
        render_mode="rgb_array"
    )

    state, _ = env.reset(seed=42)
    frames = []
    total_reward = 0
    terminated = False
    truncated = False

    print("Recording DQN demonstration...")

    while not (terminated or truncated):
        frames.append(env.render())

        action = model.act(state, epsilon=0.0)

        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward

    frames.append(env.render())
    env.close()

    imageio.mimsave(
        output_path,
        frames,
        fps=30,
        loop=0
    )

    print("\nDemo completed successfully!")
    print("Episode reward:", total_reward)
    print("Frames recorded:", len(frames))
    print("GIF saved to:", output_path)


if __name__ == "__main__":
    main()
