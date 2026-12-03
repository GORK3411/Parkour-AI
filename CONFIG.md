# Input configuration

Every instance of the world is one JSON file (for example [config.json](config.json),
[config_demo.json](config_demo.json), [config_complex.json](config_complex.json)).
It is read by `rules.load_config(path)` in [rules/world.py](rules/world.py), which returns
`(world, runners, chasers)`. All lenses read the same file, so changing a value changes every lens.

```bash
python demo.py search --config config_demo.json
```

## Top-level keys

| Key | Type | Required | Used by | Meaning |
|---|---|---|---|---|
| `grid` | `n × m` numbers | yes | all | What each cell is (pit, goal, ground, slippery) |
| `heights` | `n × m` integers | yes | all | Ground height of each cell |
| `h_edges` | `n × (m−1)` integers | yes | all | Obstacles between left–right neighbours |
| `v_edges` | `(n−1) × m` integers | yes | all | Obstacles between up–down neighbours |
| `probs` | object | no (default `{}`) | MDP / RL | Rule-wide failure probabilities |
| `runners` | list of players (or one object) | no (default `[]`) | all | Runners, in turn order |
| `chasers` | list of players (or one object) | no (default `[]`) | Game | Chasers, in turn order |
| `_comment` | string | no | — | Free text, ignored by the code (JSON has no comments) |

Any key starting with `_` is just a note for humans. Unknown keys are ignored.

`load_config` checks the shapes: if `heights`, `h_edges` or `v_edges` do not match the size of
`grid`, it raises a `ValueError` naming the array and the expected shape.

## `grid` — cell types

Indexed `grid[row][col]`, row 0 at the top, column 0 on the left. Positions are `[row, col]`.

| Value | Meaning |
|---|---|
| `0` | Pit (falling in kills) |
| `-1` | Goal cell. Search lens: every `-1` is a checkpoint (in row-major order, placeholder until decided) |
| `≥ 1` | Ground (the exact value does not matter; use `1`) |
| `0 < p < 1` | Slippery ground: a move onto it succeeds with probability `p` (MDP / RL only; plain ground for Search and Game) |

## `heights` — ground heights

Integers, same shape as `grid`. Kept separate so that goal and slippery cells can have any height.
The value under a pit is ignored (use `0` by convention).

High walls are **not** stored: there is a high wall between any two orthogonal neighbours with
different heights.

## `h_edges` / `v_edges` — obstacles on edges

| Array | Shape | `[r][c]` is the edge between |
|---|---|---|
| `h_edges` | `n × (m−1)` | `(r, c)` and `(r, c+1)` |
| `v_edges` | `(n−1) × m` | `(r, c)` and `(r+1, c)` |

| Value | Meaning |
|---|---|
| `0` | Nothing |
| `1` | Low wall |
| `2` | Bars |

## Players (`runners` and `chasers`)

Each player is one object. The number of players is the length of the list; the order of the
list is the turn order. A single object instead of a list counts as one player.

| Field | Type | Constraint | Meaning |
|---|---|---|---|
| `start` | `[row, col]` | inside the map, not a pit | Starting cell |
| `stamina` | int | `0 ≤ stamina ≤ max_stamina` | Starting stamina |
| `max_stamina` | int | `≥ 0` | Stamina cap |
| `climb` | int | `≥ 1` | Max height difference climbable with a high wall |
| `jump_length` | int | `≥ 2` | Used in the jump distance `(h_src − h_dst) + jump_length` |
| `safe_drop` | int | `≥ 0` | No move may land more than `safe_drop` levels lower; below 2, no drop is possible |

All six fields are required. `Player.__post_init__` in [player.py](player.py) raises a
`ValueError` if a constraint is broken.

## `probs` — failure probabilities (MDP / RL only)

Search and Game ignore this object, so it may be `{}`. The current keys are **placeholders**
(the values are still to decide, see "Still to decide" in [CLAUDE.md](CLAUDE.md)):

| Key | Example | Meaning |
|---|---|---|
| `jump_fail_base` | `0.1` | Failure chance of the shortest jump |
| `jump_fail_per_cell` | `0.05` | Extra failure chance per extra cell of jump distance |
| `high_wall_fail_low_stamina` | `0.2` | Failure chance of a high wall when stamina is low |
| `low_stamina_threshold` | `2` | At or below this stamina, the high wall can fail |
| `chain_penalty` | `0.1` | Extra failure chance per extra obstacle in a chain (+10 points) |

Per-cell slip probabilities are **not** here: they are the `grid` values `0 < p < 1`.

## Not in the config file (command-line flags)

Algorithm settings are flags of [demo.py](demo.py), not config keys:

- `search`: `--algo`, `--heuristic`
- `game`: `--algo`, `--depth`, `--eval`, `--max-rounds`, `--seed`
- `mdp`: `--algo`, `--gamma`, `--theta`, `--max-iter`, `--view`, `--every`, `--max-steps`, `--seed`

Run `python demo.py <lens> --help` for the full list.

## Full example

5×5 map, one runner, one chaser (this is [config.json](config.json)):

```json
{
  "_comment": "Small 5x5 test instance. Values are placeholders.",

  "grid": [
    [1, 1,   1, 1, 1],
    [1, 0,   1, 1, 1],
    [1, 1, 0.8, 0, 1],
    [1, 1,   1, 1, 1],
    [1, 1,   1, 1, -1]
  ],

  "heights": [
    [3, 3, 2, 2, 2],
    [3, 0, 2, 3, 2],
    [2, 2, 2, 0, 1],
    [2, 1, 1, 1, 1],
    [2, 1, 1, 1, 1]
  ],

  "h_edges": [
    [0, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 0]
  ],

  "v_edges": [
    [0, 2, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
  ],

  "probs": {
    "jump_fail_base": 0.1,
    "jump_fail_per_cell": 0.05,
    "high_wall_fail_low_stamina": 0.2,
    "low_stamina_threshold": 2,
    "chain_penalty": 0.1
  },

  "runners": [
    {"start": [0, 0], "stamina": 5, "climb": 2, "max_stamina": 5, "jump_length": 2, "safe_drop": 2}
  ],

  "chasers": [
    {"start": [3, 0], "stamina": 5, "climb": 2, "max_stamina": 5, "jump_length": 2, "safe_drop": 2}
  ]
}
```

Reading it:

- `(1, 1)` and `(2, 3)` are pits; `(4, 4)` is the goal; `(2, 2)` is slippery (`p = 0.8`).
- `h_edges[1][2] = 1`: low wall between `(1, 2)` and `(1, 3)`. `h_edges[3][1] = 1`: low wall between `(3, 1)` and `(3, 2)`.
- `v_edges[0][1] = 2`: bars between `(0, 1)` and `(1, 1)`, so a player on `(0, 1)` can swing over the pit to `(2, 1)` (if `(2, 1)` is not higher than `(0, 1)`).
- `(0, 1)` (height 3) and `(0, 2)` (height 2) differ in height: there is a high wall between them.
