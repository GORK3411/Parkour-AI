# Parkour-AI

AI master's group project (ESIB/USJ, 2026-2027). A parkour course on a height map (pits, walls,
bars, slippery cells, stamina) is modelled with four lenses from the course:

- **Search:** one or more runners must reach every checkpoint in as few turns as possible
  (DFS, BFS, UCS, greedy, A*).
- **Adversarial search:** runners against chasers (minimax, alpha-beta, expectimax).
- **MDP:** one runner in a world where moves can fail (value iteration, policy iteration).
- **RL** (bonus, not started): Q-learning on the MDP world.

The full game rules and the plan for each lens are in [CLAUDE.md](CLAUDE.md). The full config file
reference is in [CONFIG.md](CONFIG.md).

## Setup

Python 3.10 or newer, with the four libraries allowed by the brief:

```bash
pip install -r requirements.txt      # numpy, pandas, matplotlib, pytest
```

Run every command below from the **repository root**: the modules import each other by top-level
name (`import rules`, `from player import ...`).

---

## Code sections

| Section | Where | What it does |
|---|---|---|
| Config files | `*.json` | One file = one instance: map, obstacles, player stats, probabilities, rewards. Every world parameter lives here. |
| Players | `player.py` | `Player` (fixed stats: `climb`, `max_stamina`, `jump_length`, `safe_drop`) and `PlayerState` (position, stamina, chain counter). |
| Shared rules | `rules/` | The movement rules, written once and used by every lens: `actions.py` (action kinds), `world.py` (config loading, cell and edge helpers), `effects.py` (stamina costs, `apply`, `end_turn`, `at_goal`), `moves.py` (`legal_actions`). |
| Search lens | `problems/search/` | `SearchState`, `SearchProblem`, one generic `graph_search` with the fringes in `fringes/` (stack, queue, priority), and `heuristics.py` (3 admissible + 1 inadmissible heuristic, admissibility and consistency checks). |
| Game lens | `problems/game/` | `GameState`, `GameProblem` (turns, tags, terminal test, utility), and `adversarial.py` (minimax, alpha-beta, expectimax, node counters). |
| MDP lens | `problems/mdp/` | `mdp_problem.py` (states, transitions with failures, rewards), `solvers.py` (value and policy iteration), `simulate.py` (rollouts, search plan vs MDP policy). |
| RL lens | — | Not started. |
| Demo | `demo.py`, `viewer_template.html` | Runs one lens and shows the run step by step in a web page. |
| Experiments | `experiments/`, `experiment_game.py`, `compare_heuristics.py` | Regenerate the tables and figures of the report. |
| Tests | `tests/`, `pytest.ini` | Correctness tests, each on its own small map in `tests/configs/`. |

Config files in the repository:

| File | Use |
|---|---|
| `search_small.json`, `search_medium.json`, `search_large.json` | Search instances (5×5, 8×8, 12×12), used by the experiments |
| `config_demo.json` | 5×5 demo map with 2 runners |
| `config.json`, `config_complex.json` | General configs (1 runner, 1 chaser, MDP block) |

---

## Creating a configuration

A configuration is one JSON file. Every lens reads the same file (`rules.load_config`), so the
easiest start is to copy an existing one (`config.json` is a small complete example) and edit it.
Then pass it to any script with `--config my_map.json`.

### 1. Draw the map (`grid` and `heights`)

Two `n × m` arrays, indexed `[row][col]`, row 0 at the top. Positions are always `[row, col]`.

| `grid` value | Cell |
|---|---|
| `1` | Ground |
| `0` | Pit (falling in kills) |
| `-1` | Goal: a checkpoint for Search, the finish for Game, the goal for MDP |
| `0 < p < 1` | Slippery ground: a move onto it succeeds with probability `p` (MDP only) |

`heights` gives the ground height of every cell (use `0` under pits). High walls are not written
anywhere: there is one between any two neighbours with different heights.

### 2. Place the obstacles (`h_edges` and `v_edges`)

Obstacles sit on the edges between neighbouring cells. Values: `0` nothing, `1` low wall, `2` bars.

| Array | Shape | `[r][c]` is the edge between |
|---|---|---|
| `h_edges` | `n × (m−1)` | `(r, c)` and `(r, c+1)` (left–right) |
| `v_edges` | `(n−1) × m` | `(r, c)` and `(r+1, c)` (up–down) |

### 3. Add the players (`runners` and `chasers`)

A list of objects; the list order is the turn order. Chasers are only used by the game lens, and
the MDP lens uses only the first runner.

| Field | Constraint | Meaning |
|---|---|---|
| `start` | inside the map, not a pit | Starting cell `[row, col]` |
| `stamina` | `0 … max_stamina` | Starting stamina |
| `max_stamina` | `≥ 0` | Stamina cap |
| `climb` | `≥ 1` | Max height climbable with a high wall |
| `jump_length` | `≥ 2` | Jump reach = `(h_src − h_dst) + jump_length` |
| `safe_drop` | `≥ 0` | No move may land more than `safe_drop` levels lower; below 2, no drop |

All six fields are required. To make a copy of `config_complex.json` with a given number of
runners and chasers: `python create_custom_config.py <num_runners> <num_chasers>` (writes
`config_custom.json`).

### 4. MDP only: `probs` and `mdp`

Search and Game ignore these two blocks, so they can be left out there.

| Key | Meaning |
|---|---|
| `probs.jump_fail_base`, `probs.jump_fail_per_cell` | Jump failure: base chance, plus this much per extra cell of distance |
| `probs.high_wall_fail`, `probs.low_wall_fail`, `probs.bars_fail` | Obstacle failure chances |
| `probs.high_wall_fail_low_stamina`, `probs.low_stamina_threshold` | High wall failure chance at or below this stamina |
| `probs.chain_penalty` | Extra failure chance per obstacle already crossed in the chain |
| `mdp.goal_reward`, `mdp.death_reward`, `mdp.living_reward` | Rewards |
| `mdp.gamma` | Discount (the `--gamma` flag overrides it) |
| `mdp.goal` | `[row, col]` of the goal, needed only if the map has several `-1` cells |

### Examples

Each example is a complete file: save it (e.g. as `my_search.json`) and run the command under it.

**Search.** A 3×3 map: start on `(0, 0)`, a pit in the middle, bars from `(0, 1)` over the pit to
`(2, 1)`, and the checkpoint on `(2, 2)`.

```json
{
  "_comment": "Keys starting with _ are notes and are ignored.",
  "grid":    [[1, 1, 1], [1, 0, 1], [1, 1, -1]],
  "heights": [[1, 1, 1], [1, 0, 1], [1, 1,  1]],
  "h_edges": [[0, 0], [0, 0], [0, 0]],
  "v_edges": [[0, 2, 0], [0, 0, 0]],
  "runners": [
    {"start": [0, 0], "stamina": 3, "climb": 2, "max_stamina": 3, "jump_length": 2, "safe_drop": 2}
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
  "grid":    [[1, 1, 1, -1], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
  "heights": [[1, 1, 1,  1], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
  "h_edges": [[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]],
  "v_edges": [[0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
  "runners": [
    {"start": [3, 0], "stamina": 3, "climb": 2, "max_stamina": 3, "jump_length": 2, "safe_drop": 2}
  ],
  "chasers": [
    {"start": [0, 0], "stamina": 3, "climb": 2, "max_stamina": 3, "jump_length": 2, "safe_drop": 2}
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
  "grid":    [[1, 1, 1, 1], [1, 0, 0.7, 1], [1, 0, 1, 1], [1, 1, 1, -1]],
  "heights": [[2, 2, 1, 1], [2, 0, 1,   1], [2, 0, 1, 1], [1, 1, 1,  1]],
  "h_edges": [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
  "v_edges": [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
  "probs": {
    "jump_fail_base": 0.1, "jump_fail_per_cell": 0.05,
    "high_wall_fail": 0.05, "high_wall_fail_low_stamina": 0.2, "low_stamina_threshold": 1,
    "low_wall_fail": 0.05, "bars_fail": 0.1, "chain_penalty": 0.1
  },
  "mdp": {"goal_reward": 10, "death_reward": -10, "living_reward": -1, "gamma": 0.9},
  "runners": [
    {"start": [0, 0], "stamina": 3, "climb": 2, "max_stamina": 3, "jump_length": 2, "safe_drop": 2}
  ]
}
```

```bash
python demo.py mdp --config my_mdp.json --algo vi
python demo.py mdp --config my_mdp.json --algo pi --view iterations --every 2
```

One file can serve every lens: put the `chasers`, `probs` and `mdp` blocks in the same file, as
`config.json` does.

If an array has the wrong shape or a player stat breaks its constraint, loading stops with a
`ValueError` that names the problem (e.g. `h_edges has shape (3, 3), expected (3, 2)`).

---

## Running a demo

```bash
python demo.py <lens> --config <file.json> [flags]
```

The lens (`search`, `game` or `mdp`) comes **first**. The script runs it, writes a self-contained
web page (`demo.html` by default) and opens it in the browser. `python demo.py <lens> --help`
lists the flags of a lens.

**Flags shared by every lens**

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | required | Map and rules file (JSON) |
| `--out FILE` | `demo.html` | Where the page is written |
| `--no-open` | off | Write the page without opening the browser |

**Search**

| Flag | Choices | Default |
|---|---|---|
| `--algo` | `dfs`, `bfs`, `ucs`, `greedy`, `astar` | `astar` |
| `--heuristic` | `h_admissible_1`, `h_admissible_2`, `h_admissible_3`, `h_inadmissible` (greedy and A* only) | `h_admissible_2` |

**Game**

| Flag | Choices | Default |
|---|---|---|
| `--algo` | `minimax`, `alphabeta`, `expectimax` | `alphabeta` |
| `--opponent-type` | `optimal`, `random` | `optimal` |
| `--depth` | plies of lookahead | `4` |
| `--eval` | `distance` | `distance` |
| `--max-rounds` | integer | `50` |
| `--seed` | integer | `0` |

**MDP**

| Flag | Choices | Default |
|---|---|---|
| `--algo` | `vi`, `pi` | `vi` |
| `--gamma` | float | config's `mdp.gamma` |
| `--theta` | convergence threshold | `1e-6` |
| `--max-iter` | iteration cap | `1000` |
| `--view` | `rollout` (one run of the policy), `iterations` (values as they converge) | `rollout` |
| `--every` | with `iterations`: one frame every k iterations | `10` |
| `--max-steps` | with `rollout`: length cap | `50` |
| `--seed` | integer | `0` |

**Examples**

```bash
python demo.py search --config search_small.json                         # A*, default heuristic
python demo.py search --config search_medium.json --algo ucs
python demo.py search --config search_medium.json --heuristic h_inadmissible
python demo.py game   --config config.json --algo alphabeta --depth 4
python demo.py game   --config config.json --algo expectimax --opponent-type random --seed 1
python demo.py mdp    --config config.json --algo pi --gamma 0.95
python demo.py mdp    --config config.json --view iterations --every 2
```

In the page: `←` / `→` step through the run, `Space` plays / pauses, `Home` / `End` jump to the
first / last step, `Q` / `E` rotate the map.

---

## Running an experiment

```bash
python experiments/experiment_search.py              # search lens, ~25 s
python experiments/experiment_search.py --out my_dir # write somewhere else
python experiment_game.py                            # game 2 × 2 experiment (prints the results)
python compare_heuristics.py --configs search_small.json search_medium.json
```

- `experiment_search.py` writes every search table (CSV + Markdown) and figure (PNG) of the report
  into `results/` (ignored by git), from the three `search_*.json` maps with fixed seeds. Two runs
  give identical files, except the timing columns.
- `experiment_game.py` plays 30 games per cell of the 2 × 2 experiment (agent assumes an optimal
  or random opponent × the opponent actually is optimal or random) and prints win rates and node
  counts.
- `compare_heuristics.py` prints, for each config, the states expanded, cost and time of A* with
  each heuristic against UCS.
- `experiments/experiment_game.py`, `experiment_mdp.py` and `experiment_rl.py` are still empty.

---

## Running the tests

```bash
python -m pytest            # every test
python -m pytest -v         # one line per test
python -m pytest tests/test_search.py      # one file
python -m pytest -k consistent             # tests whose name contains "consistent"
python -m pytest -x                        # stop at the first failure
```

`pytest.ini` puts the repository root on the import path and points pytest at `tests/`. The RL
tests are skipped placeholders until that lens exists.

| File | What it checks |
|---|---|
| `tests/test_rules.py` | Config loading, stamina costs, legal actions in hand-checked positions, chains and `END_TURN`, blocking, drops, `apply`, `at_goal` |
| `tests/test_search.py` | UCS and A* find the optimal cost (checked against an exhaustive solver); every strategy reaches the goal; heuristic values by hand; admissibility and consistency checks; the inadmissible counterexample |
| `tests/test_game.py` | Alpha-beta returns the same root value as minimax |
| `tests/test_mdp.py` | Transition model (probabilities sum to 1, hand-computed outcomes, failures, rewards); value iteration and policy iteration agree |
| `tests/test_rl.py` | Skipped (RL not implemented) |

If you get `ModuleNotFoundError: No module named 'rules'`, you are not in the repository root.
If it says `numpy` or `pytest`, the active Python is missing a library: activate the right
environment or run `pip install -r requirements.txt`.
