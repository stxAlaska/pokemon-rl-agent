from __future__ import annotations

from typing import Optional

import gymnasium
import numpy as np

from bridge.bizhawk_connection import BizHawkConnection
from env.observation import build_observation, get_observation_space, parse_state_string
from env.rewards import RewardCalculator


class PokemonFireRedEnv(gymnasium.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config: dict, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.action_space = gymnasium.spaces.Discrete(9)
        self.observation_space = get_observation_space()
        self.bizhawk = BizHawkConnection(
            host=config["bizhawk"]["host"],
            port=int(config["bizhawk"]["port"]),
            timeout=float(config["bizhawk"]["timeout"]),
        )
        self.reward_calc = RewardCalculator(config)
        self.current_step = 0
        self.prev_state_dict: dict[str, int] = {}
        self.curr_state_dict: dict[str, int] = {}
        self.max_steps = int(config["training"]["max_steps_per_episode"])

        if not self.bizhawk.connect():
            raise RuntimeError("Unable to connect to BizHawk bridge.")

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.current_step = 0
        self.reward_calc.reset()

        raw_state = self.bizhawk.reset()
        self.curr_state_dict = parse_state_string(raw_state)
        self.prev_state_dict = dict(self.curr_state_dict)

        observation = build_observation(self.curr_state_dict)
        return observation, {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        raw_state = self.bizhawk.send_action(action)
        self.prev_state_dict = dict(self.curr_state_dict)
        self.curr_state_dict = parse_state_string(raw_state)
        self.current_step += 1

        terminated_loss = self.reward_calc._is_full_blackout(self.curr_state_dict)
        terminated_win = self.curr_state_dict.get("bdg", 0) >= 8
        terminated = terminated_loss or terminated_win
        truncated = self.current_step >= self.max_steps

        reward, breakdown = self.reward_calc.calculate(
            self.prev_state_dict,
            self.curr_state_dict,
            terminated,
        )
        observation = build_observation(self.curr_state_dict)

        slot0_hp_ratio = self.curr_state_dict.get("p0hp", 0) / max(
            self.curr_state_dict.get("p0hm", 1),
            1,
        )
        info: dict[str, int | float | bool] = {
            "step": self.current_step,
            "badges": self.curr_state_dict.get("bdg", 0),
            "player_level": max(self.curr_state_dict.get("p0lv", 1), 1),
            "map_id": self.curr_state_dict.get("map", 0),
            "in_battle": int(self.curr_state_dict.get("bat", 0) != 0),
            "party_size": self.curr_state_dict.get("psz", 0),
            "faint_count": self.reward_calc._count_fainted(self.curr_state_dict),
            "terminated_win": terminated_win,
            "terminated_loss": terminated_loss,
            "truncated": truncated,
            "player_hp_ratio": float(np.clip(slot0_hp_ratio, 0.0, 1.0)),
        }
        for key, value in breakdown.items():
            info[f"reward_{key}"] = value

        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        return None

    def close(self) -> None:
        self.bizhawk.close()
