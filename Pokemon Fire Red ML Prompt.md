# Codex Prompt: Pokémon Fire Red Reinforcement Learning Agent

You are an expert Python and Lua developer. Your task is to generate a complete,
working codebase for a Reinforcement Learning agent that plays Pokémon Fire Red
using the BizHawk emulator. Every file must be fully implemented — no stubs,
no placeholder comments like "implement this later", no pseudocode.

Read this entire document before writing a single line of code.

---

## Tech Stack (Do Not Deviate)

| Component        | Choice                                          |
|------------------|-------------------------------------------------|
| Language         | Python 3.10+                                    |
| Emulator         | BizHawk 2.9.1 (Windows)                         |
| RL Framework     | Stable-Baselines3 2.3.2                         |
| RL Algorithm     | PPO with MlpPolicy                              |
| Monitoring       | Weights & Biases (wandb 0.17.0)                 |
| OS               | Windows 11                                      |
| CPU              | AMD Ryzen 7 9800X3D                             |
| PyTorch          | CPU-only build (torch==2.3.1+cpu) — no GPU      |
| Gym Interface    | Gymnasium 0.29.1                                |

**Critical hardware note:** The machine has an AMD Radeon RX 9070 XT GPU.
ROCm on Windows for this GPU is an unstable public preview. Do NOT configure
any GPU support. Explicitly force `torch.device("cpu")` everywhere. Do not
use CUDA detection, DirectML, or ROCm. The policy network is a small MLP
and CPU training is perfectly appropriate.

---

## Project File Structure

Generate exactly these files, in exactly this structure:

```
pokemon_rl/
│
├── train.py
├── evaluate.py
├── config.yaml
├── requirements.txt
├── verify_setup.py
│
├── bizhawk/
│   └── pokemon_bridge.lua
│
├── bridge/
│   ├── __init__.py
│   └── bizhawk_connection.py
│
├── env/
│   ├── __init__.py
│   ├── pokemon_env.py
│   ├── observation.py
│   └── rewards.py
│
└── callbacks/
    ├── __init__.py
    └── wandb_logger.py
```

---

## File: requirements.txt

Pin all versions exactly. Use the CPU-only PyTorch index URL:

```
# Install PyTorch separately first:
# pip install torch==2.3.1+cpu --index-url https://download.pytorch.org/whl/cpu
#
# Then install the rest:
# pip install -r requirements.txt

stable-baselines3==2.3.2
gymnasium==0.29.1
numpy==1.26.4
wandb==0.17.0
pyyaml==6.0.1
```

---

## File: config.yaml

```yaml
bizhawk:
  host: "127.0.0.1"
  port: 12345
  timeout: 10
  save_state_path: "C:/BizHawk/States/fire_red_start.State"

training:
  total_timesteps: 10_000_000
  checkpoint_every: 50_000
  max_steps_per_episode: 50000
  log_dir: "C:/pokemon_rl/logs"
  model_dir: "C:/pokemon_rl/models"

ppo:
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  ent_coef: 0.01
  vf_coef: 0.5
  max_grad_norm: 0.5

rewards:
  # Progress rewards
  earn_badge:           50.0
  level_up:             2.0
  defeat_elite_four:    100.0
  defeat_champion:      500.0
  new_location:         1.0
  win_trainer_battle:   5.0
  win_gym_battle:       20.0
  survive_low_hp:       1.5

  # Penalty: individual pokemon faints (NOT end of episode)
  pokemon_faint:        -10.0

  # Penalty: full party wipe = episode over (blackout)
  full_blackout:        -100.0

  # Per-step penalty for efficiency
  step_penalty:         -0.001

  # Dense shaping
  hp_shape_coefficient: 0.002

wandb:
  project: "pokemon-fire-red-rl"
  run_name: "run_001"
  entity: null
```

---

## File: bizhawk/pokemon_bridge.lua

This Lua script runs inside BizHawk. It is the server half of the communication
bridge. It opens a TCP socket, waits for Python to send action numbers, executes
button presses, reads RAM, and sends the game state back.

### Requirements for this file:

**Action map (integer → GBA button):**
```
0 = A
1 = B
2 = Up
3 = Down
4 = Left
5 = Right
6 = Start
7 = Select
8 = WAIT (do nothing, just advance frames)
```

**Frame skip:** Hold each action for exactly 24 frames before reading state.
This is approximately 0.4 seconds at 60fps and matches human decision speed.

**RAM addresses to read (Fire Red USA v1.0):**

Party data structure: Fire Red stores each party member in a 100-byte (0x64)
struct. The party starts at base address 0x02024284. Each subsequent party
member is offset by 0x64 bytes.

Read the following for EACH of the 6 party slots:
- Current HP  : base + (slot_index * 0x64) + 0x38  (2 bytes, u16 little-endian)
- Max HP      : base + (slot_index * 0x64) + 0x3A  (2 bytes, u16 little-endian)
- Species ID  : base + (slot_index * 0x64) + 0x00  (2 bytes, u16 little-endian)
- Level       : base + (slot_index * 0x64) + 0x54  (1 byte, u8)
- Status      : base + (slot_index * 0x64) + 0x50  (4 bytes, u32 little-endian)

Also read:
- Party size      : 0x02024029  (1 byte — how many pokemon are in party, 1-6)
- In battle flag  : 0x02022ABC  (4 bytes — 0 = not in battle, nonzero = in battle)
- Battle type     : 0x02022B05  (1 byte — 0 = wild, 1 = trainer)
- Active enemy HP current : 0x02024304  (2 bytes)
- Active enemy HP max     : 0x02024308  (2 bytes)
- Active enemy species    : 0x02024350  (2 bytes)
- Active enemy level      : 0x020243C4  (1 byte)
- Map ID          : 0x02036DFC  (2 bytes)
- Player X        : 0x02036E00  (4 bytes)
- Player Y        : 0x02036E04  (4 bytes)
- Badges bitmask  : 0x02025044  (1 byte — bit 0=badge1 ... bit 7=badge8)
- Money           : 0x02025978  (4 bytes)

**State string format:**
Build a pipe-delimited key=value string. For party slots use indexed keys:
`p0hp`, `p0hm`, `p0sp`, `p0lv`, `p0st` for slot 0,
`p1hp`, `p1hm`, `p1sp`, `p1lv`, `p1st` for slot 1, etc. through slot 5.

Full format:
```
psz=N|p0hp=N|p0hm=N|p0sp=N|p0lv=N|p0st=N|p1hp=N|...|p5st=N|
bat=N|btp=N|ehp=N|ehm=N|esp=N|elv=N|
map=N|px=N|py=N|bdg=N|mon=N
```
(all on one line, terminated with a newline character \n)

**Reset handling:**
When Python sends the string "RESET", load the save state from the path hardcoded
at the top of the file: `C:\\BizHawk\\States\\fire_red_start.State`
Then send back the initial state string.

**Startup:**
On script start, print "READY\n" to the socket so Python knows to connect.

---

## File: bridge/bizhawk_connection.py

A Python TCP client that communicates with the Lua bridge.

### Class: `BizHawkConnection`

```python
__init__(self, host: str, port: int, timeout: float)
connect(self) -> bool        # retry 10 times with 1s delay; return False if all fail
send_action(self, action: int) -> str   # send int, receive state string
reset(self) -> str           # send "RESET", receive initial state string
close(self)                  # close socket cleanly
_receive(self) -> str        # internal: read until newline, decode utf-8, strip
```

**connect()** must:
1. Create a new `socket.socket(socket.AF_INET, socket.SOCK_STREAM)`
2. Set timeout via `settimeout()`
3. Call `connect((host, port))`
4. Wait for the "READY" message
5. On `ConnectionRefusedError` or `socket.timeout`, sleep 1s and retry
6. Print a clear error message if all 10 attempts fail

**_receive()** must handle TCP stream fragmentation — keep reading chunks until
a newline character is found, then join and strip.

---

## File: env/observation.py

Parses the BizHawk state string and builds a normalized numpy observation vector.

### Constants

```python
PARTY_SIZE = 6      # maximum party slots
MAX_SPECIES = 386   # max species ID in Fire Red
MAX_LEVEL = 100
MAX_MAPS = 450
MAX_MAP_COORD = 100
OBSERVATION_SIZE = 20  # see vector layout below
```

### Function: `parse_state_string(state_str: str) -> dict[str, int]`

Split on `|`, then split each pair on `=`. Convert all values to int.
Return a dict. Handle malformed input gracefully (skip bad pairs).

### Function: `build_observation(state: dict[str, int]) -> np.ndarray`

Build a float32 numpy array of shape `(OBSERVATION_SIZE,)`.

**Observation vector layout (20 values):**

```
Index  Key(s)        Description
──────────────────────────────────────────────────────────────────
0      p0hp/p0hm     Slot 0 HP ratio (current/max), 0.0 if empty
1      p1hp/p1hm     Slot 1 HP ratio
2      p2hp/p2hm     Slot 2 HP ratio
3      p3hp/p3hm     Slot 3 HP ratio
4      p4hp/p4hm     Slot 4 HP ratio
5      p5hp/p5hm     Slot 5 HP ratio
6      p0lv          Slot 0 level / 100.0
7      p0sp          Slot 0 species / 386.0
8      p0st          Slot 0 has status (1.0 if status != 0, else 0.0)
9      psz           Party size / 6.0
10     bat           In battle (0.0 or 1.0)
11     btp           Battle type (0.0=wild, 1.0=trainer)
12     ehp/ehm       Enemy HP ratio
13     elv           Enemy level / 100.0
14     esp           Enemy species / 386.0
15     map           Map ID / 450.0
16     px            Player X / 100.0
17     py            Player Y / 100.0
18     bdg           Badges / 8.0
19     mon           Money / 999999.0 (clamped)
```

**HP ratio for each slot:**
- If party slot is empty (species == 0 OR slot_index >= party_size): use 0.0
- If max HP is 0: use 0.0
- Otherwise: current_hp / max_hp
- Clamp all values to [0.0, 1.0] with `np.clip`

### Function: `get_observation_space() -> gymnasium.spaces.Box`

Return `gymnasium.spaces.Box(low=0.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32)`

---

## File: env/rewards.py

### Class: `RewardCalculator`

```python
__init__(self, config: dict)
reset(self)
calculate(self, prev_state: dict, curr_state: dict, done: bool) -> tuple[float, dict]
_count_fainted(self, state: dict) -> int   # count slots where hp==0 and species!=0
_is_full_blackout(self, state: dict) -> bool
```

**`__init__`:**
- Load all reward/penalty values from `config["rewards"]`
- Initialize `self.visited_maps: set = set()`
- Initialize `self.prev_faint_count: int = 0`
  (tracks how many pokemon were already fainted last step, to avoid double-penalizing)

**`reset()`:**
- Clear `self.visited_maps`
- Reset `self.prev_faint_count = 0`

**`_count_fainted(state)`:**
Count how many party slots have species != 0 AND current_hp == 0.
Use `state.get("psz", 1)` to know how many slots are active.

**`_is_full_blackout(state)`:**
Returns True if ALL active party slots are fainted.
`active_slots = state.get("psz", 1)`
All slots 0..active_slots-1 must have hp == 0 AND species != 0.

**`calculate(prev_state, curr_state, done)`:**

Apply rewards in this order. Track each component in a `breakdown: dict`.

1. **Step penalty** — always apply `self.penalty_step` every step.

2. **Individual faint detection:**
   - `curr_faint_count = self._count_fainted(curr_state)`
   - `new_faints = max(0, curr_faint_count - self.prev_faint_count)`
   - If `new_faints > 0`: apply `self.penalty_pokemon_faint * new_faints`
   - Update `self.prev_faint_count = curr_faint_count`
   - This is NOT terminal. The episode continues until full blackout.

3. **Full blackout check:**
   - If `self._is_full_blackout(curr_state)`:
     - Apply `self.penalty_full_blackout`
     - Add to breakdown and return early (no other rewards)

4. **Badge progress:**
   - `curr_badges = curr_state.get("bdg", 0)`
   - `prev_badges = prev_state.get("bdg", 0)`
   - If `curr_badges > prev_badges`: reward `self.reward_badge * (curr_badges - prev_badges)`

5. **Level up:**
   - Compare slot 0 level: `p0lv`
   - If `curr_lv > prev_lv`: reward `self.reward_level_up * (curr_lv - prev_lv)`

6. **New map exploration:**
   - `curr_map = curr_state.get("map", 0)`
   - If `curr_map not in self.visited_maps`: reward `self.reward_new_location`, add to set

7. **Survive low HP:**
   - If slot 0's HP ratio was < 0.20 in prev_state AND slot 0 HP > 0 in curr_state:
     reward `self.reward_survive_low_hp`

8. **HP shaping (dense, continuous):**
   - `slot0_hp_ratio = curr_state.get("p0hp", 0) / max(curr_state.get("p0hm", 1), 1)`
   - `hp_shape = max(0.0, slot0_hp_ratio - 0.5) * config["rewards"]["hp_shape_coefficient"]`
   - Add to reward

9. **Champion defeat check:**
   - If `curr_badges >= 8` and transition from `prev_badges < 8`: reward `self.reward_champion`
   - Mark as terminal win in breakdown: `breakdown["terminal_win"] = True`

Return `(reward, breakdown)`. `breakdown["total"]` should equal the sum of all components.

---

## File: env/pokemon_env.py

### Class: `PokemonFireRedEnv(gymnasium.Env)`

```python
metadata = {"render_modes": ["human"]}

__init__(self, config: dict, render_mode: Optional[str] = None)
reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]
step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]
render(self)      # no-op, BizHawk shows the window
close(self)       # call self.bizhawk.close()
```

**`__init__`:**
- `self.action_space = gymnasium.spaces.Discrete(9)`
- `self.observation_space = get_observation_space()`
- Create `BizHawkConnection` from config
- Create `RewardCalculator` from config
- Initialize `self.current_step = 0`
- Initialize `self.prev_state_dict: dict = {}`
- Initialize `self.curr_state_dict: dict = {}`
- Initialize `self.max_steps = config["training"]["max_steps_per_episode"]`
- Call `self.bizhawk.connect()` — raise `RuntimeError` if it returns False

**`reset()`:**
- Call `super().reset(seed=seed)`
- Reset step counter and reward calculator
- Call `self.bizhawk.reset()` → raw state string
- Parse with `parse_state_string()` → set both `prev_state_dict` and `curr_state_dict`
- Return `(build_observation(self.curr_state_dict), {})`

**`step(action)`:**
1. Send action to BizHawk: `raw = self.bizhawk.send_action(action)`
2. Update states: `prev = curr`, parse new `curr` from raw
3. Increment `self.current_step`
4. Determine termination:
   - `terminated_loss = self.reward_calc._is_full_blackout(self.curr_state_dict)`
   - `terminated_win = self.curr_state_dict.get("bdg", 0) >= 8`  *(proxy — refine later)*
   - `terminated = terminated_loss or terminated_win`
   - `truncated = self.current_step >= self.max_steps`
5. Compute reward: `reward, breakdown = self.reward_calc.calculate(prev, curr, terminated)`
6. Build observation
7. Build info dict containing: step, all breakdown keys prefixed with "reward_",
   badges, player level, map_id, in_battle, party_size, faint_count,
   terminated_win, terminated_loss, truncated
8. Return `(observation, reward, terminated, truncated, info)`

---

## File: callbacks/wandb_logger.py

### Class: `WandBCallback(BaseCallback)`

**`__init__(self, verbose=0)`:**
- Call `super().__init__(verbose)`
- Initialize: `self._ep_rewards = []`, `self._ep_lengths = []`, `self._ep_badges = []`

**`_on_step(self) -> bool`:**
- Get `infos = self.locals.get("infos", [{}])`
- For each info in infos:
  - If `"episode"` in info: log to wandb and append to tracking lists
  - Episode log keys: `episode/reward`, `episode/length`, `episode/badges`,
    `episode/won`, `episode/lost`, `episode/faint_count`, `timestep`
- Every 500 steps: log step-level metrics from infos[0]:
  `step/player_hp_ratio`, `step/badges`, `step/in_battle`, `step/map_id`,
  `step/reward_total`, `step/faint_count`, `timestep`
- Return `True`

**`_on_rollout_end(self)`:**
- If `len(self._ep_rewards) > 0`: log rollout means and clear lists
- Log keys: `rollout/mean_reward`, `rollout/mean_length`, `rollout/mean_badges`,
  `rollout/episodes`, `timestep`

---

## File: train.py

Implement the full training script with these exact steps:

1. Parse `config.yaml` with PyYAML
2. Create output directories (`log_dir`, `model_dir`) with `pathlib.Path.mkdir(parents=True, exist_ok=True)`
3. Initialize WandB with `wandb.init(project=..., name=..., config=config, save_code=True)`
4. Print the WandB run URL
5. Create `PokemonFireRedEnv(config=config)`
6. Wrap with `stable_baselines3.common.monitor.Monitor(env, filename=...)`
7. Set `device = torch.device("cpu")` — do not detect or use GPU
8. Create `PPO("MlpPolicy", env, device=device, **ppo_config, verbose=1, tensorboard_log=log_dir)`
9. Print the policy network architecture with `print(model.policy)`
10. Create `CheckpointCallback` and `WandBCallback`, combine with `CallbackList`
11. Call `model.learn(total_timesteps=..., callback=callbacks, progress_bar=True)`
    wrapped in `try/except KeyboardInterrupt` — save model on interrupt
12. Save final model to `model_dir / "pokemon_ppo_final"`
13. Call `wandb.finish()`

---

## File: evaluate.py

A script to load a trained model and run it against the game without training.

Accept a command-line argument `--model` for the model path.
Run 10 evaluation episodes. Print episode stats (reward, length, badges, outcome).
Log results to WandB under `eval/` prefix.
Do NOT update the model weights during evaluation.
Use `model.predict(obs, deterministic=True)` for greedy action selection.

---

## File: verify_setup.py

A standalone script that checks the environment is correctly configured.
Run this BEFORE training to catch problems early.

Check and print status for each of:
1. Python version >= 3.10
2. `torch` imports and version == "2.3.1+cpu"
3. `torch.cuda.is_available()` returns False (GPU must NOT be active)
4. `stable_baselines3` imports and version == "2.3.2"
5. `gymnasium` imports and version == "0.29.1"
6. `wandb` imports (check auth with `wandb.api.api_key is not None`)
7. `config.yaml` exists and is valid YAML
8. BizHawk save state file exists at the path in config
9. TCP connection to BizHawk (attempt connect, print "BizHawk reachable" or "BizHawk not running")

Print a clear PASS/FAIL for each check. At the end, print overall status.
Exit with code 1 if any check fails.

---

## Critical Implementation Rules

Follow every one of these. They are not suggestions.

**1. No GPU code anywhere.**
Never write `torch.cuda`, `torch.backends.cudnn`, ROCm, DirectML, or any GPU
detection. The device is always `torch.device("cpu")`.

**2. Full party awareness.**
The episode DOES NOT end when a single Pokémon faints. A single faint is a
penalty (-10). The episode ends ONLY when ALL active party slots are at 0 HP
(full blackout). The `_is_full_blackout()` method must check every slot from 0
to `party_size - 1`.

**3. Double-faint protection.**
`RewardCalculator` must track `prev_faint_count`. Only penalize NEW faints each
step — not faints that already happened in previous steps. Without this, a fainted
pokemon will trigger a -10 penalty every single step for the rest of the episode.

**4. No division by zero.**
Wherever HP ratio is computed: `max(hp_max, 1)` before dividing. Wherever level
is read: clamp minimum to 1. Wherever species is used as an empty-slot check:
treat species == 0 as "empty slot".

**5. TCP receive must handle fragmentation.**
The `_receive()` method in `BizHawkConnection` must loop and accumulate chunks
until it finds a `\n`. Never assume a single `recv()` returns a complete message.

**6. Observation size must match constant.**
`OBSERVATION_SIZE = 20`. The array returned by `build_observation()` must have
exactly 20 elements. If you add or remove elements, update the constant too.
Mismatches between the observation space and the actual array will crash SB3.

**7. All config values come from config.yaml.**
Do not hardcode reward values, hyperparameters, paths, or port numbers in Python.
Read everything from the config dict passed to each class.

**8. Every `__init__.py` must exist.**
Even if empty. Python needs them to treat directories as packages.

**9. Write comments for non-obvious logic.**
Explain what RAM addresses represent, why specific normalization denominators
are used (e.g., `/ 386.0` because max species in Fire Red is 386), and why
the faint double-penalty protection is needed.

**10. Lua script uses little-endian reads.**
GBA is a little-endian architecture. All multi-byte RAM reads in Lua must use
`memory.read_u16_le()` and `memory.read_u32_le()`, never the big-endian variants.

---

## What the Agent Is Trying to Do

This is a standard (no challenge rules) Pokémon Fire Red playthrough.
The goal is to defeat the Elite Four and Champion.

The agent:
- Can have up to 6 Pokémon in its party
- Should be penalized when a party member faints, but the run continues
- Should only have the episode end when ALL 6 (or however many are in party) faint
- Should be rewarded for gym badges, leveling, exploring new areas
- Has no item restrictions, no battle mode restrictions, no catch restrictions
- Wins when it defeats the Champion (proxy: 8 badges for now)

The agent cannot read text or understand menus visually. It learns purely from
the numerical state vector and the reward signal. It will discover over millions
of steps that pressing A in battle menus leads to more reward.

---

## Reward Summary Table

| Event                                | Reward     | Terminal? |
|--------------------------------------|------------|-----------|
| Earn a badge                         | +50.0      | No        |
| Level up (per level)                 | +2.0       | No        |
| Defeat Elite Four member (proxy)     | +100.0     | No        |
| Defeat Champion (8th badge)          | +500.0     | Yes (win) |
| New map/location explored            | +1.0       | No        |
| Survive with HP < 20%                | +1.5       | No        |
| HP above 50% (continuous shaping)    | up to +0.002/step | No |
| Individual Pokémon faints            | -10.0      | No        |
| Full party wipe (all fainted)        | -100.0     | Yes (loss)|
| Per step (efficiency)                | -0.001     | No        |
| Max steps reached                    | 0.0        | Truncated |

---

## Expected Behavior During Training

- **Steps 0–50,000:** Random button mashing. Agent wanders Pallet Town.
- **Steps 50,000–200,000:** Agent learns movement rewards. Starts navigating.
- **Steps 200,000–1,000,000:** Agent discovers battle mechanics. Starts fighting.
- **Steps 1,000,000–5,000,000:** Badge progression begins. Gym 1 cleared.
- **Steps 5,000,000+:** Multi-gym completion. Elite Four attempts.

Mean episode reward trending upward in WandB is success, even if it looks
random in the emulator window. Trust the charts, not the visuals.

---

## Deliver all files complete and ready to run.

Do not ask clarifying questions. Make reasonable assumptions where a detail is
unspecified and document your assumption in a comment. The only acceptable output
is the complete file tree described above, with every file fully implemented.
