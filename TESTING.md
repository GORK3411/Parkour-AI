# Running the tests

## 1. Setup (once)

You need Python 3.10 or newer with the allowed libraries:

```bash
pip install numpy pandas matplotlib pytest
```

If you use conda, activate an environment that has all four first (e.g. `conda activate AI`).
Check with:

```bash
python -c "import numpy, pandas, matplotlib, pytest; print('ok')"
```

## 2. Run the tests

Always run from the **repository root** (the folder with `config.json` and `pytest.ini`):

```bash
python -m pytest            # every test
python -m pytest -v         # one line per test
python -m pytest -q         # short summary only
```

`pytest.ini` puts the repository root on the import path and tells pytest to look in `tests/`,
so plain `pytest` works too.

Expected result: `150 passed` in under a minute (the RL and MDP experiment smoke tests take
about 10 seconds each).

### Run only part of the tests

```bash
python -m pytest tests/test_search.py                    # one file
python -m pytest -k consistent                           # tests whose name contains "consistent"
python -m pytest -k "admissible and not inadmissible"    # name filters can be combined
python -m pytest -k h_admissible_2                       # every test of one heuristic
python -m pytest -x                                      # stop at the first failure
```

## 3. What is tested

Tests only check correctness: they write no files. Each test file uses its own small map in
`tests/configs/`, small enough that every expected answer is worked out by hand. These maps are
never used by the scripts in `experiments/`, and the experiment maps (`search_small/medium/large.json`) are
never used by the tests.

| File | Map | What it checks |
|---|---|---|
| `tests/test_rules.py` | `rules_test.json` (5×5) | Shared rules: config loading, cell and edge helpers, stamina costs, the full list of legal actions in hand-checked positions, mid-turn and forced `END_TURN`, walls / bars / higher cells blocking jumps, drops and `safe_drop`, occupied cells, `apply`, `end_turn`, `at_goal` |
| `tests/test_search.py` | `search_test.json` (2×6) | Graph search and heuristics, see below |
| `tests/test_game.py` | — | TODO placeholders (skipped): alpha-beta = minimax root value, terminal tests, tags |
| `tests/test_mdp.py` | `mdp_tiny.json`, `config.json`, `config_complex.json`, `mdp_cliff.json`, `mdp_slippery.json` | MDP lens: probabilities sum to 1, hand-checked transitions, value iteration = policy iteration, Bellman equation and exact solve, Monte Carlo vs V(start), noise, flag overrides, replanning, the experiment script |
| `tests/test_rl.py` | `mdp_tiny.json`, `mdp_cliff.json`, `mdp_slippery.json` | RL lens: `reset` / `step` and their errors, sampled outcomes match the MDP's probabilities, Q update by hand, time-limit bootstrap, 1/N and rescaled step sizes, seeds, the agent only uses `reset` / `step` / `actions` / `gamma`, exact grading (regret 0 for pi*, unconverged evaluation raises), regret 0 on the deterministic tiny map, the experiment script |

### `tests/test_search.py`

`search_test.json`: 1 runner on `(0,0)` with 3 stamina, checkpoint `(0,5)`. Optimal cost **2**
by hand: walk to `(0,1)`, then bars, bars, `END_TURN`. A 2-runner problem is also built in code
from the same map (the second runner has other stats), and the edge cases use other checkpoint
lists on the same map.

| Test | What it checks |
|---|---|
| `test_exhaustive_solver_finds_the_hand_computed_cost` | An independent Bellman-Ford over every reachable state finds cost 2 |
| `test_ucs_returns_the_optimal_cost` | UCS finds cost 2 (required by the brief) |
| `test_astar_returns_the_optimal_cost` | A* with each admissible heuristic finds cost 2 (required by the brief) |
| `test_astar_matches_ucs_with_two_runners` | Same with 2 runners: A* = UCS = exhaustive solver |
| `test_every_strategy_reaches_the_goal_and_never_beats_the_optimum` | DFS, BFS, greedy and A* all reach a real goal, at cost ≥ 2 |
| `test_path_cost_counts_turns` | Path cost = number of turn-ending actions |
| `test_start_already_on_the_goal` | Every strategy returns cost 0 with 0 states expanded |
| `test_unreachable_goal` | Checkpoint on a pit: every strategy returns `None` after expanding every reachable state |
| `test_heuristic_values_at_the_start`, `..._mid_chain` | Heuristic values worked out by hand |
| `test_bfs_turn_distance_values` | `h_admissible_3` by hand: 2 at the start (= h\*), 1 mid-chain, 1 mid-chain on the checkpoint |
| `test_heuristic_is_zero_at_every_goal` | Every heuristic is 0 in every goal state |
| `test_admissible` / `test_consistent` | `check_admissible` and `check_consistent` find no violation (1 and 2 runners) |
| `test_bfs_turn_distance_dominates_the_count` | `h_admissible_3 ≥ h_admissible_1` on every reachable state (1 and 2 runners) |
| `test_bfs_turn_distance_shares_tables_...` | Runners with the same movement stats share one table |
| `test_inadmissible_counterexample` | Start state: `h_inadmissible = 5`, true cost 2 |
| `test_check_admissible_catches_...`, `test_check_consistent_catches_...` | The checks do catch the inadmissible heuristic |

## 4. Experiments (not tests)

```bash
python experiments/experiment_search.py   # search lens
python experiments/experiment_mdp.py      # MDP lens (about 3 min)
python experiments/experiment_rl.py       # RL lens (about 4 min)
```

Regenerates every table (CSV + Markdown) and figure (PNG) of the report into `results/`
(ignored by git), from `search_small.json`, `search_medium.json` and `search_large.json` with
fixed seeds. Two runs give identical files, except the `time_ms` and `h4_precompute_ms` columns. Takes about 25 seconds.
The MDP and RL scripts read their maps (`mdp_cliff.json`, `mdp_slippery.json`) and, for RL, every
setting from the config's `rl` block. The game and cross-lens parts are TODO until those lenses exist.

To compare the heuristics quickly in the terminal:

```bash
python compare_heuristics.py --configs search_small.json
```

## 5. Common problems

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'rules'` (or `player`) | You are not in the repository root. `cd` there and run again. |
| `ModuleNotFoundError: No module named 'numpy'` / `'pytest'` | The active Python is missing a library: activate the right environment or `pip install` it. |
| VS Code underlines `import pytest` | VS Code's selected interpreter has no pytest. Pick the right one with *Python: Select Interpreter*. |
