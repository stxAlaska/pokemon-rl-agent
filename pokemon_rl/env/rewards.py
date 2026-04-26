from __future__ import annotations


class RewardCalculator:
    def __init__(self, config: dict) -> None:
        rewards_config = config["rewards"]
        self.config = config
        self.reward_badge = float(rewards_config["earn_badge"])
        self.reward_level_up = float(rewards_config["level_up"])
        self.reward_elite_four = float(rewards_config["defeat_elite_four"])
        self.reward_champion = float(rewards_config["defeat_champion"])
        self.reward_new_location = float(rewards_config["new_location"])
        self.reward_trainer_battle = float(rewards_config["win_trainer_battle"])
        self.reward_gym_battle = float(rewards_config["win_gym_battle"])
        self.reward_survive_low_hp = float(rewards_config["survive_low_hp"])
        self.penalty_pokemon_faint = float(rewards_config["pokemon_faint"])
        self.penalty_full_blackout = float(rewards_config["full_blackout"])
        self.penalty_step = float(rewards_config["step_penalty"])
        self.hp_shape_coefficient = float(rewards_config["hp_shape_coefficient"])

        self.visited_maps: set[int] = set()
        # We track the previous faint count so already-fainted party members do
        # not trigger the faint penalty again on every subsequent step.
        self.prev_faint_count: int = 0

    def reset(self) -> None:
        self.visited_maps.clear()
        self.prev_faint_count = 0

    def _count_fainted(self, state: dict[str, int]) -> int:
        party_size = max(int(state.get("psz", 1)), 0)
        fainted = 0
        for slot_index in range(party_size):
            species = state.get(f"p{slot_index}sp", 0)
            hp = state.get(f"p{slot_index}hp", 0)
            if species != 0 and hp == 0:
                fainted += 1
        return fainted

    def _is_full_blackout(self, state: dict[str, int]) -> bool:
        active_slots = max(int(state.get("psz", 1)), 0)
        if active_slots <= 0:
            return False

        for slot_index in range(active_slots):
            species = state.get(f"p{slot_index}sp", 0)
            hp = state.get(f"p{slot_index}hp", 0)
            if species == 0 or hp > 0:
                return False
        return True

    def calculate(
        self,
        prev_state: dict[str, int],
        curr_state: dict[str, int],
        done: bool,
    ) -> tuple[float, dict]:
        reward = 0.0
        breakdown: dict[str, float | bool] = {}

        reward += self.penalty_step
        breakdown["step_penalty"] = self.penalty_step

        curr_faint_count = self._count_fainted(curr_state)
        new_faints = max(0, curr_faint_count - self.prev_faint_count)
        if new_faints > 0:
            faint_penalty = self.penalty_pokemon_faint * new_faints
            reward += faint_penalty
            breakdown["pokemon_faint"] = faint_penalty
        self.prev_faint_count = curr_faint_count

        if self._is_full_blackout(curr_state):
            reward += self.penalty_full_blackout
            breakdown["full_blackout"] = self.penalty_full_blackout
            breakdown["total"] = reward
            breakdown["done"] = done
            return reward, breakdown

        curr_badges = curr_state.get("bdg", 0)
        prev_badges = prev_state.get("bdg", 0)
        if curr_badges > prev_badges:
            badge_reward = self.reward_badge * (curr_badges - prev_badges)
            reward += badge_reward
            breakdown["earn_badge"] = badge_reward

        curr_level = max(curr_state.get("p0lv", 1), 1)
        prev_level = max(prev_state.get("p0lv", 1), 1)
        if curr_level > prev_level:
            level_reward = self.reward_level_up * (curr_level - prev_level)
            reward += level_reward
            breakdown["level_up"] = level_reward

        curr_map = curr_state.get("map", 0)
        if curr_map not in self.visited_maps:
            reward += self.reward_new_location
            breakdown["new_location"] = self.reward_new_location
            self.visited_maps.add(curr_map)

        prev_hp_ratio = prev_state.get("p0hp", 0) / max(prev_state.get("p0hm", 1), 1)
        if prev_hp_ratio < 0.20 and curr_state.get("p0hp", 0) > 0:
            reward += self.reward_survive_low_hp
            breakdown["survive_low_hp"] = self.reward_survive_low_hp

        slot0_hp_ratio = curr_state.get("p0hp", 0) / max(curr_state.get("p0hm", 1), 1)
        hp_shape = max(0.0, slot0_hp_ratio - 0.5) * self.hp_shape_coefficient
        reward += hp_shape
        breakdown["hp_shape"] = hp_shape

        if curr_badges >= 8 and prev_badges < 8:
            reward += self.reward_champion
            breakdown["defeat_champion"] = self.reward_champion
            breakdown["terminal_win"] = True

        breakdown["total"] = reward
        breakdown["done"] = done
        return reward, breakdown
