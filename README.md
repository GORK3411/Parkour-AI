# Parkour-AI

AI master's group project (ESIB/USJ, 2026-2027). A parkour course on a height map (pits, walls,
bars, slippery cells, stamina) is modelled with four lenses from the course:

- **Search:** one or more runners must reach every checkpoint in as few turns as possible
  (DFS, BFS, UCS, greedy, A\*).
- **Adversarial search:** runners against chasers (minimax, alpha-beta, expectimax).
- **MDP:** one runner in a world where moves can fail (value iteration, policy iteration).
- **RL** (bonus): Q-learning on the MDP world, without access to the model, graded against value
  iteration.

Every lens uses the same movement rules (written once, in `rules/`) and reads the same kind of
config file, so changing a value in a config changes every lens at once. Every algorithm is
written by us; the only libraries used are numpy, pandas, matplotlib and pytest.

## Setup

Python 3.10 or newer, with the four allowed libraries:

```bash
pip install -r requirements.txt      # numpy, pandas, matplotlib, pytest
```

Run every command below from the **repository root**: the modules import each other by top-level
name (`import rules`, `from player import ...`).

---

## The world in brief

A **turn** is one walk, jump, drop or rest, **or** a chain of obstacles closed by `End turn`. At
the end of every turn the player gains +1 stamina (up to `max_stamina`). An action the player
cannot pay for cannot be done.

| Action    | Effect                                                                                                 | Stamina                              | Ends turn   |
| --------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------ | ----------- |
| Walk      | 1 cell, same height or 1 lower                                                                         | 0                                    | yes         |
| Drop      | to a neighbour 2 to `safe_drop` levels lower                                                           | 0                                    | yes         |
| Jump      | straight line in 8 directions, 2 to `(h_src − h_dst) + jump_length` cells; lands at −1, 0 or +1 height | `2 × distance`, −1 if down, +1 if up | yes         |
| Rest      | stay in place                                                                                          | +2 in total                          | yes         |
| Low wall  | cross to the next cell                                                                                 | 1                                    | no (chains) |
| Bars      | move 2 cells, over a gap or a pit                                                                      | 1                                    | no (chains) |
| High wall | climb to a neighbour 1 to `climb` levels higher                                                        | 2                                    | no (chains) |
| End turn  | close a chain of obstacles                                                                             | 0                                    | yes         |

A goal (checkpoint, finish or MDP goal) counts only when the player is on its cell and **not in
the middle of a chain**. Players cannot share a cell, except a chaser tagging a runner.

What each lens adds:

- **Search:** the runners cooperate; the path cost is the total number of turns (obstacles cost
  0, the action that ends the turn costs 1). The goal is every checkpoint done by any runner.
- **Game:** each round, every runner plays, then every chaser (one turn = one ply; runners are
  MAX, chasers MIN). A chaser ending its move on a runner tags it out. Runners win if one reaches
  the finish or one is still free after the round limit; chasers win if every runner is out.
  Utility is ±1.
- **MDP:** one runner. A move onto a slippery cell can slip (the runner loses the next turn), a
  jump fails more often the longer it is (the runner falls on a cell along the line), walls and
  bars can fail, and every extra obstacle in a chain adds failure chance. A fall into a pit or
  of more than `safe_drop` levels kills. State = position, stamina, chain counter.
- **RL:** the same world as the MDP, but the transition probabilities and rewards are hidden
  behind `reset()` and `step(action)`. The agent only sees its state, the legal actions (the
  movement rules are public) and the reward and next state each step returns. The model is used
  only after training, to grade the learned policy against value iteration.

---

## Code sections

| Section      | Where                                    | What it does                                                                                                                                                                                                                                                            |
| ------------ | ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Players      | `player.py`                              | `Player` (fixed stats: `climb`, `max_stamina`, `jump_length`, `safe_drop`) and `PlayerState` (position, stamina, chain counter).                                                                                                                                        |
| Shared rules | `rules/`                                 | The movement rules, written once and used by every lens: `actions.py` (action kinds), `world.py` (config loading, cell and edge helpers), `effects.py` (stamina costs, `apply`, `end_turn`, `at_goal`), `moves.py` (`legal_actions`), `render.py` (matplotlib drawing). |
| Search lens  | `problems/search/`                       | `search_state.py`, `search_problem.py`, `node.py`, one generic `graph_search` with the fringes in `fringes/` (stack, queue, priority), and `heuristics.py` (3 admissible + 1 inadmissible heuristic, admissibility and consistency checks).                             |
| Game lens    | `problems/game/`                         | `game_state.py`, `game_problem.py` (turns, tags, terminal test, utility), and `adversarial.py` (minimax, alpha-beta, expectimax, expectimax with pruning, node counters).                                                                                               |
| MDP lens     | `problems/mdp/`                          | `mdp_problem.py` (states, transitions with failures, rewards, the `noise` multiplier), `solvers.py` (value and policy iteration), `simulate.py` (rollouts; the search plan run blindly or with replanning, against the MDP policy).                                     |
| RL lens      | `problems/rl/`                           | `env.py` (`ParkourEnv`: the MDP hidden behind `reset()` / `step()`, with its own seeded randomness), `q_learning.py` (tabular Q-learning, ε-greedy with a linear decay, three step sizes: rescaled 1/(1+(1−γ)N(s,a)), 1/N(s,a) or constant α; greedy policy), `evaluate.py` (exact grading: regret against value iteration's policy, agreement). |
| Demo         | `demo.py`, `viewer_template.html`        | Runs one lens and shows the run step by step in a web page.                                                                                                                                                                                                             |
| Experiments  | `experiments/`                           | One script per lens; each regenerates the tables and figures of the report into `results/`, with fixed seeds.                                                                                                                                                           |
| Configs      | `experiments/configs/`                   | The maps used by the demo and the experiments (one JSON file = one instance).                                                                                                                                                                                           |
| Tests        | `tests/`, `tests/configs/`, `pytest.ini` | Correctness tests, mostly on small hand-checked maps in `tests/configs/`.                                                                                                                                                                                               |
| Config tool  | `create_custom_config.py`                | Copies `config_complex.json` with a chosen number of runners and chasers (see below).                                                                                                                                                                                   |

Config files in `experiments/configs/`:

| File                                                                                                 | Use                                                                                                                              |
| ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `search_small.json`, `search_medium.json`, `search_large.json`                                       | Search instances (5×5, 8×8, 12×12), used by the search experiments                                                               |
| `config.json`, `config_neutral.json`, `config_advantage_runner.json`, `config_advantage_chaser.json` | Game maps (1 runner vs 1 chaser) used by the game experiments: default (5×5), balanced, runner-favoured, chaser-favoured (12×12) |
| `game_neutral.json`                                                                                  | 6×10 game map, 3 runners vs 3 chasers, symmetric                                                                                 |
| `mdp_cliff.json`, `mdp_slippery.json`                                                                | MDP and RL experiment maps: a risky short row vs a safe detour; a corridor of slippery cells (both have an `rl` block)            |
| `mdp_living_noise.json`, `mdp_gamma.json`                                                            | MDP demo maps for the living reward, noise and γ presets (see [MDP demo maps](#mdp-demo-maps))                                   |
| `config_demo.json`                                                                                   | 5×5 demo map with 2 runners                                                                                                      |
| `config_complex.json`                                                                                | 10×10 general config (1 runner, 1 chaser, MDP block)                                                                             |
| `config_custom.json`                                                                                 | Written by `create_custom_config.py`                                                                                             |

`config.json` and `config_complex.json` hold every block (chasers, `probs`, `mdp`), so they work
with every lens. All probabilities and rewards in these files are placeholders until the group
decides the final values.

---

## Creating a configuration

A configuration is one JSON file. Every lens reads the same file (`rules.load_config`), so the
easiest start is to copy an existing one (`experiments/configs/config.json` is a small complete
example) and edit it. Then pass it to the demo with `--config my_map.json`. Keys starting with
`_` are notes and are ignored.

### 1. Draw the map (`grid` and `heights`)

Two `n × m` arrays, indexed `[row][col]`, row 0 at the top. Positions are always `[row, col]`.

| `grid` value | Cell                                                                     |
| ------------ | ------------------------------------------------------------------------ |
| `1`          | Ground                                                                   |
| `0`          | Pit (falling in kills)                                                   |
| `-1`         | Goal: a checkpoint for Search, the finish for Game, the goal for MDP     |
| `0 < p < 1`  | Slippery ground: a move onto it succeeds with probability `p` (MDP only) |

`heights` gives the ground height of every cell (use `0` under pits). High walls are not written
anywhere: there is one between any two neighbours with different heights.

### 2. Place the obstacles (`h_edges` and `v_edges`)

Obstacles sit on the edges between neighbouring cells. Values: `0` nothing, `1` low wall, `2` bars.

| Array     | Shape       | `[r][c]` is the edge between         |
| --------- | ----------- | ------------------------------------ |
| `h_edges` | `n × (m−1)` | `(r, c)` and `(r, c+1)` (left–right) |
| `v_edges` | `(n−1) × m` | `(r, c)` and `(r+1, c)` (up–down)    |

### 3. Add the players (`runners` and `chasers`)

A list of objects; the list order is the turn order. Chasers are only used by the game lens, and
the MDP lens uses only the first runner.

| Field         | Constraint                | Meaning                                                               |
| ------------- | ------------------------- | --------------------------------------------------------------------- |
| `start`       | inside the map, not a pit | Starting cell `[row, col]`                                            |
| `stamina`     | `0 … max_stamina`         | Starting stamina                                                      |
| `max_stamina` | `≥ 0`                     | Stamina cap                                                           |
| `climb`       | `≥ 1`                     | Max height climbable with a high wall                                 |
| `jump_length` | `≥ 2`                     | Jump reach = `(h_src − h_dst) + jump_length`                          |
| `safe_drop`   | `≥ 0`                     | No move may land more than `safe_drop` levels lower; below 2, no drop |

All six fields are required. To make a copy of `experiments/configs/config_complex.json` with a
given number of runners and chasers:

```bash
python create_custom_config.py <num_runners> <num_chasers>   # writes experiments/configs/config_custom.json
```

### 4. MDP only: `probs` and `mdp`

Search and Game ignore these two blocks, so they can be left out there.

| Key                                                               | Meaning                                                                                                          |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `probs.jump_fail_base`, `probs.jump_fail_per_cell`                | Jump failure: base chance, plus this much per extra cell of distance                                             |
| `probs.high_wall_fail`, `probs.low_wall_fail`, `probs.bars_fail`  | Obstacle failure chances                                                                                         |
| `probs.high_wall_fail_low_stamina`, `probs.low_stamina_threshold` | High wall failure chance at or below this stamina                                                                |
| `probs.chain_penalty`                                             | Extra failure chance per obstacle already crossed in the chain                                                   |
| `mdp.goal_reward`, `mdp.death_reward`, `mdp.living_reward`        | Rewards (`living_reward` is given for every turn that ends)                                                      |
| `mdp.gamma`                                                       | Discount                                                                                                         |
| `mdp.noise`                                                       | Optional, default `1`. Multiplies every failure and slip chance: `0` = deterministic world, `2` = twice as risky |
| `mdp.goal`                                                        | `[row, col]` of the goal, needed only if the map has several `-1` cells                                          |
| `mdp.demo_living_rewards`, `mdp.demo_noises`, `mdp.demo_gammas`   | Optional lists of values the demo solves in advance, to switch between them in the page                          |

Every value in the `mdp` block can be overridden from the command line (see the MDP demo flags).

### 5. RL only: `rl`

The RL lens uses the `probs` and `mdp` blocks (the hidden world) plus an `rl` block with the
learning and evaluation settings. `mdp_cliff.json` and `mdp_slippery.json` have one to copy.

| Key                                                         | Meaning                                                                                       |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `episodes`, `max_steps`                                     | Training episodes, and the action limit of one episode                                        |
| `step_size`, `alpha`                                        | `"rescaled"` (α = 1/(1+(1−γ)N(s,a))), `"visits"` (α = 1/N(s,a)) or `"constant"` (uses `alpha`) |
| `compare_step_sizes`                                        | Step sizes compared in the learning-curve figure                                              |
| `epsilon_start`, `epsilon_end`, `epsilon_decay_episodes`    | ε-greedy exploration: from start to end, linearly over that many episodes, then flat          |
| `q_init`                                                    | Q value of an action never tried                                                              |
| `world_seed`, `agent_seeds`                                 | Seed of the world's randomness; seeds of the agent's exploration (one run per seed)           |
| `eval_every`, `eval_episodes`, `eval_seed`                  | Grade the policy every k episodes; rollouts used to compare it with value iteration, and their seed |
| `theta_eval`, `theta_vi`, `eval_max_iter`                   | Precision of the exact policy evaluation and of the reference value iteration, iteration cap  |
| `regret_tolerance`, `tie_tolerance`                         | A regret this close to 0 is reported as 0; actions this close in value count as a tie         |
| `smoothing_window`                                          | Moving average of the training curves (and of the demo's training success rate)               |

The RL lens needs γ < 1, and `regret_tolerance` must cover the evaluation precision
(`2γ/(1−γ) × (theta_eval + theta_vi)`); otherwise it stops with a `ValueError` that names the
problem.

### Examples

Each example is a complete file: save it (e.g. as `my_search.json`) and run the command under it.

**Search.** A 3×3 map: start on `(0, 0)`, a pit in the middle, bars from `(0, 1)` over the pit to
`(2, 1)`, and the checkpoint on `(2, 2)`.

```json
{
  "grid": [
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, -1]
  ],
  "heights": [
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1]
  ],
  "h_edges": [
    [0, 0],
    [0, 0],
    [0, 0]
  ],
  "v_edges": [
    [0, 2, 0],
    [0, 0, 0]
  ],
  "runners": [
    {
      "start": [0, 0],
      "stamina": 3,
      "climb": 2,
      "max_stamina": 3,
      "jump_length": 2,
      "safe_drop": 2
    }
  ]
}
```

```bash
python demo.py search --config my_search.json --algo ucs
```

**Game.** A 4×4 map: one runner on `(3, 0)` must reach the finish on `(0, 3)`, one chaser starts on
`(0, 0)` to stop it. There is a pit on `(1, 1)` with bars above it, and a low wall between `(2, 1)`
and `(2, 2)`. The game needs at least one runner, one chaser and one `-1` cell (the finish).

```json
{
  "grid": [
    [1, 1, 1, -1],
    [1, 0, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1]
  ],
  "heights": [
    [1, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1]
  ],
  "h_edges": [
    [0, 0, 0],
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0]
  ],
  "v_edges": [
    [0, 2, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0]
  ],
  "runners": [
    {
      "start": [3, 0],
      "stamina": 3,
      "climb": 2,
      "max_stamina": 3,
      "jump_length": 2,
      "safe_drop": 2
    }
  ],
  "chasers": [
    {
      "start": [0, 0],
      "stamina": 3,
      "climb": 2,
      "max_stamina": 3,
      "jump_length": 2,
      "safe_drop": 2
    }
  ]
}
```

```bash
python demo.py game --config my_game.json --algo alphabeta --depth 4
```

**MDP.** A 4×4 map: one runner on `(0, 0)`, the goal on `(3, 3)`, two pits in column 1, and a
slippery cell on `(1, 2)` (a move onto it succeeds with probability `0.7`). The left column is
one level higher, so jumping or walking down from it is possible but a failed jump can be deadly.
The MDP needs the `probs` and `mdp` blocks and exactly one `-1` cell (or `mdp.goal`).

```json
{
  "grid": [
    [1, 1, 1, 1],
    [1, 0, 0.7, 1],
    [1, 0, 1, 1],
    [1, 1, 1, -1]
  ],
  "heights": [
    [2, 2, 1, 1],
    [2, 0, 1, 1],
    [2, 0, 1, 1],
    [1, 1, 1, 1]
  ],
  "h_edges": [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ],
  "v_edges": [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0]
  ],
  "probs": {
    "jump_fail_base": 0.1,
    "jump_fail_per_cell": 0.05,
    "high_wall_fail": 0.05,
    "high_wall_fail_low_stamina": 0.2,
    "low_stamina_threshold": 1,
    "low_wall_fail": 0.05,
    "bars_fail": 0.1,
    "chain_penalty": 0.1
  },
  "mdp": {
    "goal_reward": 10,
    "death_reward": -10,
    "living_reward": -1,
    "gamma": 0.9
  },
  "runners": [
    {
      "start": [0, 0],
      "stamina": 3,
      "climb": 2,
      "max_stamina": 3,
      "jump_length": 2,
      "safe_drop": 2
    }
  ]
}
```

```bash
python demo.py mdp --config my_mdp.json --algo vi
python demo.py mdp --config my_mdp.json --algo pi --view iterations --every 2
```

One file can serve every lens: put the `chasers`, `probs` and `mdp` blocks in the same file, as
`experiments/configs/config.json` does.

If an array has the wrong shape or a player stat breaks its constraint, loading stops with a
`ValueError` that names the problem (e.g. `h_edges has shape (3, 3), expected (3, 2)`).

---

## Running a demo

```bash
python demo.py <lens> --config <file.json> [flags]
```

The lens (`search`, `game`, `mdp` or `rl`) comes **first**. The script runs it, prints a short summary,
writes a self-contained web page (`demo.html` by default, ignored by git) and opens it in the
browser. `python demo.py <lens> --help` lists the flags of a lens.

**Flags shared by every lens**

| Flag            | Default     | Meaning                                    |
| --------------- | ----------- | ------------------------------------------ |
| `--config FILE` | required    | Map and rules file (JSON)                  |
| `--out FILE`    | `demo.html` | Where the page is written                  |
| `--no-open`     | off         | Write the page without opening the browser |

**Search** (deterministic, so no seed)

| Flag          | Choices                                                                                      | Default          |
| ------------- | -------------------------------------------------------------------------------------------- | ---------------- |
| `--algo`      | `dfs`, `bfs`, `ucs`, `greedy`, `astar`                                                       | `astar`          |
| `--heuristic` | `h_admissible_1`, `h_admissible_2`, `h_admissible_3`, `h_inadmissible` (greedy and A\* only) | `h_admissible_2` |

**Game**

| Flag              | Choices / meaning                                                               | Default     |
| ----------------- | ------------------------------------------------------------------------------- | ----------- |
| `--algo`          | `minimax`, `alphabeta`, `expectimax`, `expectimax-ab` (expectimax with pruning) | `alphabeta` |
| `--opponent-type` | `optimal` (the chasers search too) or `random` (any legal action, equal chance) | `optimal`   |
| `--depth`         | plies of lookahead, for each move                                               | `4`         |
| `--eval`          | evaluation at the depth limit: `distance`                                       | `distance`  |
| `--max-rounds`    | round limit                                                                     | `50`        |

**MDP**

| Flag                         | Choices / meaning                                                         | Default                            |
| ---------------------------- | ------------------------------------------------------------------------- | ---------------------------------- |
| `--algo`                     | `vi`, `pi`                                                                | `vi`                               |
| `--gamma`                    | discount                                                                  | config's `mdp.gamma`               |
| `--living-reward`            | reward for every turn that ends                                           | config's `mdp.living_reward`       |
| `--death-reward`             | reward on death                                                           | config's `mdp.death_reward`        |
| `--goal-reward`              | reward on reaching the goal                                               | config's `mdp.goal_reward`         |
| `--noise`                    | multiplies every failure and slip chance (`0` = deterministic)            | config's `mdp.noise`, or `1`       |
| `--living-rewards R [R ...]` | solve once per value; buttons in the page switch between them             | config's `mdp.demo_living_rewards` |
| `--noises N [N ...]`         | same, one run per noise value                                             | config's `mdp.demo_noises`         |
| `--gammas G [G ...]`         | same, one run per γ                                                       | config's `mdp.demo_gammas`         |
| `--theta`                    | convergence threshold                                                     | `1e-6`                             |
| `--max-iter`                 | iteration cap                                                             | `1000`                             |
| `--view`                     | `rollout` (one run of the policy), `iterations` (values as they converge) | `rollout`                          |
| `--every`                    | with `iterations`: one frame every k iterations                           | `10`                               |
| `--max-steps`                | with `rollout`: length cap                                                | `50`                               |
| `--seed`                     | seed of the rollout's random outcomes                                     | `0`                                |

Only one parameter is switched in the page. The demo takes the first of `--living-rewards`,
`--noises`, `--gammas` that is given; if none is, the first `demo_*` list of the config whose
parameter is not fixed by its own single-value flag (e.g. `--gamma 0.5` turns off `demo_gammas`).
With no list at all, it is a single run.

**RL** (the config needs an `rl` block)

The demo trains Q-learning, then shows one rollout of the learned greedy policy with its max Q
values and arrows. The page also shows the episodes, the training success rate, and the regret
against value iteration's policy (`0` = as good as value iteration). Every training flag left out
keeps the value of the config's `rl` block.

| Flag                       | Choices / meaning                                       | Default                       |
| -------------------------- | ------------------------------------------------------- | ----------------------------- |
| `--episodes`               | training episodes                                       | config's `rl.episodes`        |
| `--step-size`              | `rescaled` (α = 1/(1+(1−γ)N(s,a))), `visits` (α = 1/N(s,a)) or `constant` (uses `--alpha`) | config's `rl.step_size`       |
| `--alpha`                  | constant step size                                      | config's `rl.alpha`           |
| `--epsilon-start`          | exploration at the first episode                        | config's `rl.epsilon_start`   |
| `--epsilon-end`            | exploration floor                                       | config's `rl.epsilon_end`     |
| `--epsilon-decay-episodes` | episodes to go from start to end                        | config's `rl.epsilon_decay_episodes` |
| `--max-steps`              | action limit per episode (training and rollout)         | config's `rl.max_steps`       |
| `--q-init`                 | Q of an action never tried                              | config's `rl.q_init`          |
| `--world-seed`             | seed of the world's randomness during training          | config's `rl.world_seed`      |
| `--agent-seed`             | seed of the agent's exploration                         | `0`                           |
| `--gamma`, `--living-reward`, `--noise` | the hidden world, as for the MDP           | config's `mdp` block          |
| `--seed`                   | seed of the rollout's random outcomes                   | `0`                           |

**Examples**

```bash
python demo.py search --config experiments/configs/search_small.json            # A*, default heuristic
python demo.py search --config experiments/configs/search_medium.json --algo ucs
python demo.py search --config experiments/configs/search_medium.json --heuristic h_inadmissible
python demo.py game   --config experiments/configs/config.json --algo alphabeta --depth 4
python demo.py game   --config experiments/configs/config_neutral.json --algo expectimax --opponent-type random
python demo.py mdp    --config experiments/configs/config.json --algo pi --gamma 0.95
python demo.py mdp    --config experiments/configs/config.json --view iterations --every 2
python demo.py mdp    --config experiments/configs/mdp_cliff.json --living-reward -3 --noise 0.5
python demo.py mdp    --config experiments/configs/mdp_cliff.json --living-rewards -3 -1 -0.2   # switch in the page
python demo.py rl     --config experiments/configs/mdp_cliff.json                         # Q-learning, then the learned policy
python demo.py rl     --config experiments/configs/mdp_slippery.json --step-size constant --alpha 0.1
python demo.py rl     --config experiments/configs/mdp_cliff.json --living-reward -3 --episodes 20000
```

In the page: `←` / `→` step through the run, `Space` plays / pauses, `Home` / `End` jump to the
first / last step, `Q` / `E` rotate the map. When several values were solved, the buttons above
the map (or the keys `1`, `2`, …) switch between them.

### MDP demo maps

Two maps are built so that each preset value gives a clearly different policy (the tests in
`tests/test_mdp.py` check every row below).

```bash
python demo.py mdp --config experiments/configs/mdp_living_noise.json                      # living reward presets
python demo.py mdp --config experiments/configs/mdp_living_noise.json --noises 0 0.5 2 10  # noise presets
python demo.py mdp --config experiments/configs/mdp_gamma.json                             # γ presets
```

`mdp_living_noise.json` (9×15) has three ways to the goal: a long safe zigzag (about 30 turns,
nothing can kill), a risky lane of stepping stones (about 7 turns, about 35 % death), and one
12-cell death jump (3 turns, 60 % death).

| Living reward | Policy                               |
| ------------- | ------------------------------------ |
| `2`           | Never goes to the goal: staying pays |
| `-0.2`        | The long safe zigzag                 |
| `-1`          | The risky stepping-stone lane        |
| `-5`          | The death jump                       |

| Noise (living reward `-1`) | Policy                                                   |
| -------------------------- | -------------------------------------------------------- |
| `0`                        | Nothing fails, so the shortest route (the jump) is safe  |
| `0.5`                      | Takes a risky route                                      |
| `2`                        | The safe route, no deadly jump                           |
| `10`                       | Every jump and bars move fails: the goal is out of reach |

`mdp_gamma.json` (4×10) has a short way ending in a 4-cell jump onto the goal (about 5 turns,
20 % death) and a safe detour (about 10 turns). With living reward `-1`, a low γ (`0.5`) takes
the jump and a high γ (`0.99`) takes the detour.

## The RL lens (`problems/rl/`, bonus)

The same world as the MDP lens, but the agent does not know the model. It only sees what
`env.step()` returns.

| Part | Where | What |
|---|---|---|
| Environment | `ParkourEnv(mdp, seed)`, `load_env(path, seed, **overrides)` | `reset() -> s`, `step(a) -> (s', r, done)`, `actions(s)`. `step` samples one outcome of the hidden MDP with its own seeded RNG. |
| Agent | `q_learning(...)`, `train(env, rl, seed)` | Tabular Q-learning, epsilon-greedy, epsilon decays linearly over `epsilon_decay_episodes`, then stays at `epsilon_end` |
| Grading | `problems/rl/evaluate.py` | Uses the model **after** training only: exact value of the learned greedy policy, regret vs value iteration |

- **What the agent may use:** `reset`, `step`, `actions` and `gamma`, and nothing else; a test runs it
  on a stub env with only those four. The legal actions are like a game controller's buttons: the
  movement rules are public, while the probabilities and rewards stay hidden.
- **Update:** `Q(s,a) += step * (r + gamma * max Q(s',.) - Q(s,a))`, where the max term is 0 when `s'`
  is GOAL or DEAD. Hitting `max_steps` is a time limit, not a terminal state, so the last update still
  uses `max Q(s', .)`.
- **Step size** (`step_size`):
  - `"constant"` uses `alpha` for every update.
  - `"visits"` uses `1 / N(s,a)`, so Q is the average of its targets.
  - `"rescaled"` (the configs' choice) uses `1 / (1 + (1 - gamma) * N(s,a))`.
  - A constant alpha keeps over-reacting to rare deaths. One death drops a risky jump's value, the
    greedy policy stops trying the jump, and the estimate stays too low.
  - `1/N` has the opposite problem: it never forgets. The first targets were computed while every Q
    was still wrong, and `1/N` keeps averaging them in forever. Its error shrinks only like
    `N^-(1 - gamma)`, which is `N^-0.1` at gamma 0.9. On the cliff with noise 0.5 and living reward
    -0.2, it stays at regret 0.07 even after 160,000 episodes.
  - `"rescaled"` divides `N` by the horizon `1 / (1 - gamma)`, so the early targets fade out about
    10 times sooner, while the step still shrinks to 0 (Robbins-Monro). It comes from gamma, so it
    adds no number to tune.
  - The learning-curve figure compares all three.
- **`q_init`:** the value of an action never tried. 0 is a neutral start, not "optimistic", because
  near the goal the true values are positive. Exploration comes from epsilon.
- **Convergence:** an epsilon floor (not GLIE) and a constant alpha do not guarantee that Q converges
  exactly. That is why we judge the greedy **policy** exactly, not the Q values.
- **Regret** = `V^{pi*}(s0) - V^{piQ}(s0)`:
  - `pi*` is value iteration's policy, solved with a tight `theta_vi`.
  - Both values come from the same exact policy evaluation, so `pi*` against itself gives exactly 0.
  - The precision is `2*gamma/(1-gamma)*(theta_eval + theta_vi)`, and values within
    `regret_tolerance` (checked to be at least that bound) are reported as 0.
  - An evaluation that stops at `eval_max_iter` raises an error instead of returning a number.

The settings come from the config's `rl` block (see [Creating a configuration](#5-rl-only-rl)).

```python
from problems.mdp import load_mdp
from problems.rl import load_env, load_rl_settings, train, greedy_policy, optimal_policy, regret

rl = load_rl_settings("experiments/configs/mdp_cliff.json")
env = load_env("experiments/configs/mdp_cliff.json", rl["world_seed"])           # overrides as load_mdp: noise=..., living_reward=...
result = train(env, rl, seed=0)                              # result.Q, .returns, .outcomes, .env_steps
mdp = load_mdp("experiments/configs/mdp_cliff.json")                             # the model: grading only
policy = greedy_policy(result, env, list(mdp.model()))
regret(mdp, policy, optimal_policy(mdp, rl["theta_vi"], rl["eval_max_iter"]), rl)   # (V_pi*, V_learned, regret)
```

Demo and experiments:

```bash
python demo.py rl --config experiments/configs/mdp_cliff.json                          # train, then roll out the learned policy
python demo.py rl --config experiments/configs/mdp_cliff.json --step-size constant     # see the constant-alpha effect
python demo.py rl --config experiments/configs/mdp_slippery.json --episodes 500 --agent-seed 2
python experiments/experiment_rl.py                                # every RL table and figure, about 4 min
```

Results (fixed seeds, `experiments/experiment_rl.py`):

- With `"rescaled"`, the learned greedy policy reaches regret 0 on every cliff seed and 0 to 0.005
  on slippery. It takes the same 9-turn cliff route as value iteration. The agent's own estimate
  of the start (-3.28 to -3.32) is also close to the true -3.30.
- With `1/N`, one cliff seed of three stays at regret 0.16, from the stale early targets.
- With a constant alpha of 0.1, the cliff stays at regret 0.26 to 0.27 on every seed, because the
  agent undervalues the diagonal jump. On slippery, all three step sizes reach about 0.
- Exploration needs time on the cliff. With epsilon decaying over 60,000 episodes instead of
  100,000, two seeds of five stayed at regret 0.07 with noise 0.5 and living reward -0.2.
- Living-reward flip (cliff): Q-learning gets regret 0 for all three values. Where its route differs
  from value iteration's, the two routes are worth the same (ties).
- The env stores each state's actions and outcomes after the first lookup (speed only). The
  120,000 cliff episodes take about 15 s per run.

The demo frames show max Q (heatmap) and the greedy action (arrows) for the runner's slice of
states. The chips show the regret against value iteration.

---

## Running the experiments

Each script reads its maps from `experiments/configs/` and writes its tables (CSV + Markdown,
ready to paste in the report) and figures (PNG) into `results/` (ignored by git). Seeds are fixed,
so two runs give identical files, except the timing columns.

```bash
python experiments/experiment_search.py    # search lens (~25 s)
python experiments/experiment_game.py      # game lens
python experiments/experiment_mdp.py       # MDP lens (about 3 min)
python experiments/experiment_rl.py        # RL lens (about 4 min)
```

Every script takes `--out DIR` to write somewhere else.

| Script                 | Extra flags                                                  | What it produces                                                                                                                                                                                                                                                                                                   |
| ---------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `experiment_search.py` | —                                                            | From the three `search_*.json` maps: instance sizes, every algorithm and heuristic (states expanded, cost, time), admissibility and consistency checks, the inadmissible counterexamples, and a figure of the states expanded.                                                                                     |
| `experiment_game.py`   | `--depth` (2), `--games` (30), `--max-rounds` (50), `--maps` | On the four game maps: the 2 × 2 experiment (runner minimax / expectimax × chaser minimax / expectimax, 30 games per cell) with win rates and nodes, a heat-map of the outcomes, a summary per map, and minimax vs alpha-beta (and expectimax vs its pruned version) node counts for depths 1 to 4.                |
| `experiment_mdp.py`    | `--episodes` (1000)                                          | On `mdp_cliff.json` and `mdp_slippery.json`: the model (S, A, T, R, γ, state counts), a transition example, VI vs PI and their convergence, the optimal policy drawn on each map, a sweep of γ / living reward / noise (table, routes, curves), and the search plan (blind and with replanning) vs the MDP policy. |
| `experiment_rl.py`     | `--configs` (`mdp_cliff.json`, `mdp_slippery.json`), `--episodes` (overrides the config, for quick checks) | Every setting comes from each map's `rl` block. The settings table; learning curves (regret of the greedy policy during training, per step size, over the agent seeds, and the training return); the learned policy vs value iteration (values, regret, agreement, success and death rates); the learned route next to value iteration's on each map; and, for each `mdp.demo_living_rewards` value, whether Q-learning finds the same route as value iteration. |

---

## Running the tests

```bash
python -m pytest                          # every test
python -m pytest -v                       # one line per test
python -m pytest tests/test_mdp.py        # one file
python -m pytest -k consistent            # tests whose name contains "consistent"
python -m pytest -x                       # stop at the first failure
```

`pytest.ini` puts the repository root on the import path and points pytest at `tests/`.

| File                   | What it checks                                                                                                                                                                                                                                                    |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/test_rules.py`  | Config loading, stamina costs, legal actions in hand-checked positions, chains and `END_TURN`, blocking, drops, `apply`, `at_goal`                                                                                                                                |
| `tests/test_search.py` | UCS and A\* find the optimal cost (checked against an exhaustive solver); every strategy reaches the goal; heuristic values by hand; admissibility and consistency checks; the inadmissible counterexample                                                        |
| `tests/test_game.py`   | Alpha-beta returns the same root value as minimax; expectimax with pruning matches expectimax; terminal tests and scores (finish, caught, rounds out); tagging                                                                                                    |
| `tests/test_mdp.py`    | Transition model (probabilities sum to 1, hand-computed outcomes, failures, rewards, noise); value iteration and policy iteration agree; replanning; the policy expected for each living reward, noise and γ preset; the demo presets; the experiment script runs |
| `tests/test_rl.py`     | `reset()` / `step()` (start state, misuse refused, outcomes sampled with the MDP's probabilities); the ε schedule; a Q update by hand; reproducibility with a seed; the agent uses only `reset`, `step`, the legal actions and γ; π\* has zero regret; settings checks; Q-learning matches value iteration on a tiny map; the 1/N step size averages; the rescaled step size; the experiment script runs |

If you get `ModuleNotFoundError: No module named 'rules'`, you are not in the repository root.
If it says `numpy` or `pytest`, the active Python is missing a library: activate the right
environment or run `pip install -r requirements.txt`.
