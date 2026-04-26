from __future__ import annotations

import gymnasium
import numpy as np

PARTY_SIZE = 6
MAX_SPECIES = 386
MAX_LEVEL = 100
MAX_MAPS = 450
MAX_MAP_COORD = 100
OBSERVATION_SIZE = 20


def parse_state_string(state_str: str) -> dict[str, int]:
    state: dict[str, int] = {}
    for pair in state_str.split("|"):
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        if not key:
            continue
        try:
            state[key] = int(value)
        except ValueError:
            continue
    return state


def _slot_hp_ratio(state: dict[str, int], slot_index: int, party_size: int) -> float:
    species = state.get(f"p{slot_index}sp", 0)
    if species == 0 or slot_index >= party_size:
        return 0.0

    hp = float(state.get(f"p{slot_index}hp", 0))
    hp_max = max(float(state.get(f"p{slot_index}hm", 0)), 1.0)
    return float(np.clip(hp / hp_max, 0.0, 1.0))


def build_observation(state: dict[str, int]) -> np.ndarray:
    party_size = int(np.clip(state.get("psz", 0), 0, PARTY_SIZE))
    slot0_status = 1.0 if state.get("p0st", 0) != 0 else 0.0
    slot0_level = max(state.get("p0lv", 1), 1)
    slot0_species = max(state.get("p0sp", 0), 0)
    enemy_hp_max = max(state.get("ehm", 0), 1)
    enemy_hp_ratio = state.get("ehp", 0) / enemy_hp_max

    # Species and map counts are normalized against known Fire Red-era limits so
    # the MLP sees all features on roughly comparable [0, 1] scales.
    values = np.array(
        [
            _slot_hp_ratio(state, 0, party_size),
            _slot_hp_ratio(state, 1, party_size),
            _slot_hp_ratio(state, 2, party_size),
            _slot_hp_ratio(state, 3, party_size),
            _slot_hp_ratio(state, 4, party_size),
            _slot_hp_ratio(state, 5, party_size),
            slot0_level / MAX_LEVEL,
            slot0_species / MAX_SPECIES,
            slot0_status,
            party_size / PARTY_SIZE,
            1.0 if state.get("bat", 0) != 0 else 0.0,
            float(np.clip(state.get("btp", 0), 0, 1)),
            enemy_hp_ratio,
            max(state.get("elv", 1), 1) / MAX_LEVEL,
            max(state.get("esp", 0), 0) / MAX_SPECIES,
            max(state.get("map", 0), 0) / MAX_MAPS,
            max(state.get("px", 0), 0) / MAX_MAP_COORD,
            max(state.get("py", 0), 0) / MAX_MAP_COORD,
            float(np.clip(state.get("bdg", 0), 0, 8)) / 8.0,
            min(max(state.get("mon", 0), 0), 999999) / 999999.0,
        ],
        dtype=np.float32,
    )
    return np.clip(values, 0.0, 1.0).astype(np.float32)


def get_observation_space() -> gymnasium.spaces.Box:
    return gymnasium.spaces.Box(
        low=0.0,
        high=1.0,
        shape=(OBSERVATION_SIZE,),
        dtype=np.float32,
    )
