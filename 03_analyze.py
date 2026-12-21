"""Stage 4: plot learning metrics, visualize greedy policy, optionally record video."""
import argparse, os, csv
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
from dqn_cartpole import DQN, evaluate_agent

def read_column(path, col):
    with open(path, newline="") as f:
        return [float(row[col]) for row in csv.DictReader(f)]

def load_model(path="outputs/cartpole_dqn.pt", device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint["config"]
    model = DQN(cfg["state_dim"], cfg["action_dim"], tuple(cfg["hidden_dims"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, cfg

def plot_results():
    os.makedirs("outputs", exist_ok=True)
    train = read_column("outputs/training_rewards.csv", "reward")
    eps = read_column("outputs/training_rewards.csv", "epsilon")
    val_ep, val = [], []
    with open("outputs/validation_rewards.csv", newline="") as f:
        for row in csv.DictReader(f):
            val_ep.append(float(row["episode"])); val.append(float(row["mean_reward"]))
    losses = read_column("outputs/losses.csv", "loss")
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0,0].plot(train, alpha=.65); ax[0,0].set_title("Training reward per episode")
    ax[0,0].set_xlabel("Episode"); ax[0,0].set_ylabel("Reward")
    window = min(20, len(train))
    if window:
        moving = np.convolve(train, np.ones(window)/window, mode="valid")
        ax[0,1].plot(np.arange(window-1, len(train)), moving)
    ax[0,1].set_title(f"Moving average (window={window})")
    ax[0,1].set_xlabel("Episode"); ax[0,1].set_ylabel("Average reward")
    if val:
        ax[1,0].plot(val_ep, val, "o-")
    ax[1,0].axhline(195, linestyle="--", label="Reference threshold: 195")
    ax[1,0].legend(); ax[1,0].set_title("Greedy validation performance")
    ax[1,0].set_xlabel("Training episode"); ax[1,0].set_ylabel("Mean reward")
    if losses: ax[1,1].plot(losses, alpha=.7)
    ax[1,1].set_title("Training loss"); ax[1,1].set_xlabel("Gradient update")
    ax[1,1].set_ylabel("Smooth L1 loss")
    fig.tight_layout(); fig.savefig("outputs/learning_curves.png", dpi=160); plt.show()
    plt.figure(figsize=(8,3)); plt.plot(eps); plt.title("Epsilon decay")
    plt.xlabel("Episode"); plt.ylabel("Epsilon"); plt.tight_layout()
    plt.savefig("outputs/epsilon_decay.png", dpi=160); plt.show()

def plot_policy(model, device):
    positions = np.linspace(-2.4, 2.4, 60)
    angles = np.linspace(-0.2094, 0.2094, 60)
    grid = np.zeros((len(angles), len(positions)))
    with torch.no_grad():
        for yi, angle in enumerate(angles):
            states = np.array([[pos, 0.0, angle, 0.0] for pos in positions], dtype=np.float32)
            q = model(torch.as_tensor(states, device=device))
            grid[yi] = q.argmax(dim=1).cpu().numpy()
    plt.figure(figsize=(9, 5))
    plt.imshow(grid, origin="lower", aspect="auto", extent=[-2.4,2.4,-0.2094,0.2094],
               cmap="coolwarm", vmin=0, vmax=1)
    plt.colorbar(ticks=[0,1], label="Action (0=left, 1=right)")
    plt.xlabel("Cart position"); plt.ylabel("Pole angle (radians)")
    plt.title("Greedy policy slice (velocity variables fixed at zero)")
    plt.tight_layout(); plt.savefig("outputs/policy_visualization.png", dpi=160); plt.show()

def record_demo(model, device, episodes=1):
    """Record RGB frames to MP4 when imageio/FFmpeg is available."""
    import imageio.v2 as imageio
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    frames = []
    for ep in range(episodes):
        state, _ = env.reset(seed=2026 + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            frames.append(env.render())
            action = model.act(state, epsilon=0.0, device=device)
            state, _, terminated, truncated, _ = env.step(action)
    env.close()
    imageio.mimsave("outputs/cartpole_demo.mp4", frames, fps=30)
    print("Saved outputs/cartpole_demo.mp4")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(device=device)
    plot_results(); plot_policy(model, device)
    env = gym.make("CartPole-v1")
    mean, scores = evaluate_agent(env, model, episodes=20, device=device, seed=300000)
    print(f"Final greedy evaluation over 20 episodes: mean={mean:.1f}, scores={scores}")
    print("Reference solved threshold is commonly 195 average over 100 episodes; "
          "this 20-episode estimate is informative, not the official 100-episode test.")
    env.close()
    if args.record:
        try: record_demo(model, device)
        except Exception as exc:
            print("Video recording unavailable:", repr(exc))
            print("Install FFmpeg and imageio-ffmpeg, then retry.")
if __name__ == "__main__":
    main()
