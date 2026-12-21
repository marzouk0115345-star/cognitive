"""Stages 2–3: train DQN, validate periodically, and save all histories."""
import argparse, os, csv, json
import gymnasium as gym
import torch
from dqn_cartpole import train_dqn

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f); writer.writerow(header); writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--buffer-capacity", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    os.makedirs("outputs", exist_ok=True)
    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")
    model, train_rewards, val_rewards, losses, epsilons, config = train_dqn(
        env, eval_env, episodes=args.episodes, hidden_dims=tuple(args.hidden_dims),
        learning_rate=args.learning_rate, buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size, seed=args.seed, device=args.device
    )
    torch.save({"model_state_dict": model.state_dict(), "config": config},
               "outputs/cartpole_dqn.pt")
    write_csv("outputs/training_rewards.csv", ["episode", "reward", "epsilon"],
              [(i+1, r, epsilons[i]) for i, r in enumerate(train_rewards)])
    write_csv("outputs/validation_rewards.csv", ["episode", "mean_reward"], val_rewards)
    write_csv("outputs/losses.csv", ["update", "loss"], enumerate(losses, start=1))

    with open("outputs/config.json", "w") as f:json.dump(config, f, indent=2, default=lambda x: int(x) if hasattr(x, "item") else str(x))
    print("Saved model and training metrics in outputs/")
    print("Last-20 training reward mean:", sum(train_rewards[-20:]) / len(train_rewards[-20:]))
    if val_rewards:
        print("Best validation mean:", max(v for _, v in val_rewards))
    env.close(); eval_env.close()

if __name__ == "__main__":
    main()
