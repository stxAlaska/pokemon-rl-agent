from __future__ import annotations

from pathlib import Path

import torch
import wandb
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from callbacks.wandb_logger import WandBCallback
from env.pokemon_env import PokemonFireRedEnv


def load_config() -> dict:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    config = load_config()

    log_dir = Path(config["training"]["log_dir"])
    model_dir = Path(config["training"]["model_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=config["wandb"]["project"],
        name=config["wandb"]["run_name"],
        entity=config["wandb"].get("entity"),
        config=config,
        save_code=True,
    )

    if run is not None and getattr(run, "url", None):
        print(f"WandB run URL: {run.url}")

    env = PokemonFireRedEnv(config=config)
    monitored_env = Monitor(
        env,
        filename=str(log_dir / "monitor.csv"),
        info_keywords=("badges", "terminated_win", "terminated_loss", "faint_count"),
    )

    # The project is intentionally CPU-only because the requested hardware setup
    # does not have a stable Windows GPU path for PyTorch.
    device = torch.device("cpu")
    model = PPO(
        "MlpPolicy",
        monitored_env,
        device=device,
        verbose=1,
        tensorboard_log=str(log_dir),
        **config["ppo"],
    )
    print(model.policy)

    checkpoint_callback = CheckpointCallback(
        save_freq=config["training"]["checkpoint_every"],
        save_path=str(model_dir),
        name_prefix="pokemon_ppo_checkpoint",
    )
    wandb_callback = WandBCallback()
    callbacks = CallbackList([checkpoint_callback, wandb_callback])

    try:
        model.learn(
            total_timesteps=config["training"]["total_timesteps"],
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        interrupt_path = model_dir / "pokemon_ppo_interrupt"
        print(f"Training interrupted; saving model to {interrupt_path}")
        model.save(str(interrupt_path))
    finally:
        final_path = model_dir / "pokemon_ppo_final"
        model.save(str(final_path))
        monitored_env.close()
        wandb.finish()


if __name__ == "__main__":
    main()
