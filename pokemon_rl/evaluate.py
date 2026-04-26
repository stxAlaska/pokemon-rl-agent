from __future__ import annotations

import argparse
from pathlib import Path

import torch
import wandb
import yaml
from stable_baselines3 import PPO

from env.pokemon_env import PokemonFireRedEnv


def load_config() -> dict:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Pokemon Fire Red PPO policy.")
    parser.add_argument("--model", required=True, help="Path to the trained model zip or directory stem.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()

    run = wandb.init(
        project=config["wandb"]["project"],
        name=f"{config['wandb']['run_name']}_eval",
        entity=config["wandb"].get("entity"),
        config=config,
        job_type="evaluation",
        save_code=True,
    )

    if run is not None and getattr(run, "url", None):
        print(f"WandB run URL: {run.url}")

    env = PokemonFireRedEnv(config=config)
    device = torch.device("cpu")
    model = PPO.load(args.model, env=env, device=device)

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    episode_badges: list[int] = []

    try:
        for episode_index in range(10):
            obs, _ = env.reset()
            done = False
            truncated = False
            total_reward = 0.0
            steps = 0
            final_info: dict = {}

            while not done and not truncated:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(int(action))
                total_reward += float(reward)
                steps += 1
                final_info = info

            badges = int(final_info.get("badges", 0))
            terminated_win = bool(final_info.get("terminated_win", False))
            terminated_loss = bool(final_info.get("terminated_loss", False))
            outcome = "win" if terminated_win else "loss" if terminated_loss else "truncated"

            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            episode_badges.append(badges)

            print(
                f"Episode {episode_index + 1}: reward={total_reward:.3f}, "
                f"length={steps}, badges={badges}, outcome={outcome}"
            )

            wandb.log(
                {
                    "eval/episode_reward": total_reward,
                    "eval/episode_length": steps,
                    "eval/episode_badges": badges,
                    "eval/episode_won": int(terminated_win),
                    "eval/episode_lost": int(terminated_loss),
                    "eval/episode_index": episode_index + 1,
                }
            )

        if episode_rewards:
            wandb.log(
                {
                    "eval/mean_reward": sum(episode_rewards) / len(episode_rewards),
                    "eval/mean_length": sum(episode_lengths) / len(episode_lengths),
                    "eval/mean_badges": sum(episode_badges) / len(episode_badges),
                }
            )
    finally:
        env.close()
        wandb.finish()


if __name__ == "__main__":
    main()
