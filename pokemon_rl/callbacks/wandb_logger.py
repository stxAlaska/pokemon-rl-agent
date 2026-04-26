from __future__ import annotations

import wandb
from stable_baselines3.common.callbacks import BaseCallback


class WandBCallback(BaseCallback):
    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._ep_rewards: list[float] = []
        self._ep_lengths: list[int] = []
        self._ep_badges: list[int] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [{}])

        for info in infos:
            if "episode" in info:
                episode = info["episode"]
                reward = float(episode.get("r", 0.0))
                length = int(episode.get("l", 0))
                badges = int(episode.get("badges", info.get("badges", 0)))
                won = bool(episode.get("terminated_win", info.get("terminated_win", False)))
                lost = bool(episode.get("terminated_loss", info.get("terminated_loss", False)))
                faint_count = int(episode.get("faint_count", info.get("faint_count", 0)))

                self._ep_rewards.append(reward)
                self._ep_lengths.append(length)
                self._ep_badges.append(badges)

                wandb.log(
                    {
                        "episode/reward": reward,
                        "episode/length": length,
                        "episode/badges": badges,
                        "episode/won": int(won),
                        "episode/lost": int(lost),
                        "episode/faint_count": faint_count,
                        "timestep": self.num_timesteps,
                    }
                )

        if self.num_timesteps % 500 == 0 and infos:
            info = infos[0]
            wandb.log(
                {
                    "step/player_hp_ratio": float(info.get("player_hp_ratio", 0.0)),
                    "step/badges": int(info.get("badges", 0)),
                    "step/in_battle": int(info.get("in_battle", 0)),
                    "step/map_id": int(info.get("map_id", 0)),
                    "step/reward_total": float(info.get("reward_total", 0.0)),
                    "step/faint_count": int(info.get("faint_count", 0)),
                    "timestep": self.num_timesteps,
                }
            )

        return True

    def _on_rollout_end(self) -> None:
        if self._ep_rewards:
            wandb.log(
                {
                    "rollout/mean_reward": sum(self._ep_rewards) / len(self._ep_rewards),
                    "rollout/mean_length": sum(self._ep_lengths) / len(self._ep_lengths),
                    "rollout/mean_badges": sum(self._ep_badges) / len(self._ep_badges),
                    "rollout/episodes": len(self._ep_rewards),
                    "timestep": self.num_timesteps,
                }
            )
            self._ep_rewards.clear()
            self._ep_lengths.clear()
            self._ep_badges.clear()
