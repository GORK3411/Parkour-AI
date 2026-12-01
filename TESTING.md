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

Expected result: `29 passed` in about 15–20 seconds.

### Run only part of the tests

```bash
python -m pytest tests/test_search.py                    # one file
python -m pytest -k consistent                           # tests whose name contains "consistent"
python -m pytest -k "admissible and not inadmissible"    # name filters can be combined
python -m pytest -k h_admissible_2                       # every test of one heuristic
python -m pytest -x                                      # stop at the first failure
```

## 3. What is tested (`tests/test_search.py`)

The tests use two tiny hand-made maps in `tests/configs/`:

| Map | Runners | Reachable states | Admissibility checked on |
|---|---|---|---|
| `heuristics_tiny.json` | 1 | 171 | every state |
| `heuristics_tiny_2runners.json` | 2 (different stats) | 6,033 | a random sample of 300 (fixed seed) |

| Test | What it checks |
|---|---|
| `test_diagonal_jumps_exist_so_distance_is_chebyshev` | Jumps can go diagonally, so the heuristics must use the Chebyshev distance |
| `test_heuristic_is_zero_at_every_goal` | Every heuristic returns 0 in every reachable goal state |
| `test_admissible` | `check_admissible` finds no state where h(s) > h*(s) (h* computed by UCS) |
| `test_consistent` | `check_consistent` finds no edge where h(s) > c + h(s') |
| `test_astar_finds_the_ucs_cost` | A* with each admissible heuristic finds the same (optimal) cost as UCS |
| `test_inadmissible_counterexample` | The hand-checked counterexample: h_inadmissible = 3 but the true cost is 2 |
| `test_check_admissible_finds_the_inadmissible_heuristic` | `check_admissible` does catch the inadmissible heuristic |

Most tests run once per map and once per heuristic, which is why there are 29 of them.

## 4. Heuristic comparison (not a test, but related)

```bash
python compare_heuristics.py                                   # config.json and config_complex.json
python compare_heuristics.py --configs tests/configs/heuristics_tiny.json
```

It prints, for UCS and for A* with each heuristic: states expanded, path cost, runtime, and
whether the cost equals the UCS cost.

## 5. Common problems

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'rules'` (or `player`) | You are not in the repository root. `cd` there and run again. |
| `ModuleNotFoundError: No module named 'numpy'` / `'pytest'` | The active Python is missing a library: activate the right environment or `pip install` it. |
| VS Code underlines `import pytest` | VS Code's selected interpreter has no pytest. Pick the right one with *Python: Select Interpreter*. |
