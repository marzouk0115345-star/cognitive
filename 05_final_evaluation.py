
import os
import csv
import gymnasium as gym
import torch

from dqn_cartpole import train_dqn, evaluate_agent


def main():
    os.makedirs("outputs/final_evaluation", exist_ok=True)

    # Best 4 configurations from Stage 5
    configs = [
        {
            "name": "Config_1",
            "lr": 0.0001,
            "hidden": (128, 128),
            "buffer": 50000
        },
        {
            "name": "Config_2",
            "lr": 0.0001,
            "hidden": (128, 128),
            "buffer": 1000
        },
        {
            "name": "Config_3",
            "lr": 0.001,
            "hidden": (64, 64),
            "buffer": 1000
        },
        {
            "name": "Config_4",
            "lr": 0.001,
            "hidden": (256, 256),
            "buffer": 10000
        }
    ]

    results = []

    for i, cfg in enumerate(configs):
        print("\n" + "=" * 55)
        print(f"Training {cfg['name']}")
        print(cfg)
        print("=" * 55)

        env = gym.make("CartPole-v1")
        eval_env = gym.make("CartPole-v1")

        seed = 2026

        model, train, val, losses, eps, training_config = train_dqn(
            env,
            eval_env,
            episodes=200,
            learning_rate=cfg["lr"],
            hidden_dims=cfg["hidden"],
            buffer_capacity=cfg["buffer"],
            seed=seed,
            validation_every=50
        )

        # Final evaluation: 100 greedy episodes
        mean_reward, scores = evaluate_agent(
            eval_env,
            model,
            episodes=100,
            seed=900000,
            device=training_config["device"]
        )

        result = {
            "name": cfg["name"],
            "learning_rate": cfg["lr"],
            "hidden_dims": "x".join(map(str, cfg["hidden"])),
            "buffer_size": cfg["buffer"],
            "mean_reward_100": mean_reward,
            "std_reward_100": float(
                torch.tensor(scores, dtype=torch.float32).std(unbiased=False)
            ),
            "min_reward": min(scores),
            "max_reward": max(scores)
        }

        results.append(result)

        model_path = (
            f"outputs/final_evaluation/{cfg['name']}.pt"
        )

        torch.save({
            "model_state_dict": model.state_dict(),
            "config": training_config
        }, model_path)

        print(f"\n{cfg['name']} Final Evaluation:")
        print(f"Mean reward over 100 episodes: {mean_reward:.2f}")
        print(f"Minimum reward: {min(scores)}")
        print(f"Maximum reward: {max(scores)}")
        print(f"Model saved: {model_path}")

        env.close()
        eval_env.close()

    output_file = "outputs/final_evaluation/final_results.csv"

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 55)
    print("FINAL COMPARISON")
    print("=" * 55)

    for result in sorted(
        results,
        key=lambda x: x["mean_reward_100"],
        reverse=True
    ):
        print(
            f"{result['name']}: "
            f"Mean = {result['mean_reward_100']:.2f}"
        )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
