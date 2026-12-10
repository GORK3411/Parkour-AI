# Running the demo

[demo.py](demo.py) runs one lens on a config file, writes the result to a web page
(`demo.html` by default) and opens it in the browser. You then step through the run one move at
a time.

Run it from the **repository root**, with an environment that has the allowed libraries
(see [TESTING.md](TESTING.md) for the setup).

```bash
python demo.py <lens> --config <file.json> [flags]
```

- `<lens>` is `search`, `game` or `mdp`. It must come **first**, before any flag.
- Each lens accepts only its own flags. A flag from another lens (for example `--depth` on
  `search`) is rejected with an error.
- `python demo.py --help` lists the lenses, and `python demo.py <lens> --help` lists that lens's
  flags.

| Lens | State |
|---|---|
| `search` | Working |
| `game` | Flags ready, lens not implemented yet (the script stops with a message) |
| `mdp` | Flags ready, lens not implemented yet (the script stops with a message) |

---

## Flags shared by every lens

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | **required** | The map and rules file (JSON). See [CONFIG.md](CONFIG.md). |
| `--out FILE` | `demo.html` | Where the page is written. |
| `--no-open` | off | Write the page but do not open the browser. |

Config files in the repository:

| File | Use |
|---|---|
| `search_small.json`, `search_medium.json`, `search_large.json` | Search instances, from small to large |
| `config_demo.json` | Demo map |
| `config.json`, `config_complex.json` | General configs |

---

## Search

Runs one strategy of the generic graph search and shows the path it finds.

| Flag | Choices | Default | Meaning |
|---|---|---|---|
| `--algo` | `dfs`, `bfs`, `ucs`, `greedy`, `astar` | `astar` | Search strategy |
| `--heuristic` | `h_admissible_1`, `h_admissible_2`, `h_admissible_3`, `h_inadmissible` | `h_admissible_2` | Heuristic. Used only by `greedy` and `astar`; ignored by the others. |

The heuristics are explained in [HEURISTICS.md](HEURISTICS.md):

| Heuristic | Idea | Admissible |
|---|---|---|
| `h_admissible_1` | Number of checkpoints left | Yes |
| `h_admissible_2` | Distance / max cells per turn | Yes |
| `h_admissible_3` | Min turns on the real map, by BFS | Yes |
| `h_inadmissible` | Sum of raw distances in cells | **No** |

### Examples

```bash
# A* with the default heuristic
python demo.py search --config search_small.json

# The uninformed strategies
python demo.py search --config search_small.json --algo bfs
python demo.py search --config search_small.json --algo dfs
python demo.py search --config search_small.json --algo ucs

# A* with each heuristic
python demo.py search --config search_medium.json --algo astar --heuristic h_admissible_1
python demo.py search --config search_medium.json --algo astar --heuristic h_admissible_3

# The inadmissible heuristic: compare its cost with UCS to see it lose optimality
python demo.py search --config search_medium.json --algo astar --heuristic h_inadmissible

# Greedy best-first
python demo.py search --config search_medium.json --algo greedy --heuristic h_admissible_2

# Save several runs side by side without opening the browser
python demo.py search --config search_large.json --algo ucs   --out ucs.html   --no-open
python demo.py search --config search_large.json --algo astar --out astar.html --no-open
```

### What the terminal prints

One summary line per run, then the path of the page:

```
[search] algo=astar, expanded=..., found=True, heuristic=h_admissible_2, cost=... | N frame(s)
Wrote C:\...\demo.html
```

| Field | Meaning |
|---|---|
| `algo` | Strategy used |
| `expanded` | Number of nodes expanded (compare UCS and A* with this) |
| `found` | Whether a solution was found |
| `heuristic` | Only shown for `greedy` and `astar` |
| `cost` | Path cost = total number of turns taken by all runners (only when a solution is found) |
| `frame(s)` | Number of steps in the page (the start plus one per action) |

If no solution exists, the page opens with a "no solution" message.

---

## Game (not implemented yet)

Plays the game out: before every move, the acting player runs one search and plays only the first
action.

| Flag | Choices | Default | Meaning |
|---|---|---|---|
| `--algo` | `minimax`, `alphabeta`, `expectimax` | `alphabeta` | Algorithm used for every move |
| `--depth` | integer | `4` | Lookahead in plies (one ply = one player's turn) |
| `--eval` | `distance` | `distance` | Evaluation function at the depth limit (placeholder list) |
| `--max-rounds` | integer | from the config | Overrides the config's `max_rounds` |
| `--seed` | integer | `0` | Random seed |

```bash
python demo.py game --config config_demo.json --algo alphabeta --depth 4
python demo.py game --config config_demo.json --algo expectimax --depth 3 --seed 1
```

---

## MDP (not implemented yet)

Solves the MDP with value or policy iteration, then shows either a rollout of the policy or the
values as they converge.

| Flag | Choices | Default | Meaning |
|---|---|---|---|
| `--algo` | `vi`, `pi` | `vi` | Value iteration or policy iteration |
| `--gamma` | float | `0.9` | Discount factor |
| `--theta` | float | `1e-6` | Convergence threshold |
| `--max-iter` | integer | `1000` | Safety cap on iterations |
| `--view` | `rollout`, `iterations` | `rollout` | What the frames show: one run of the policy, or the values every k iterations |
| `--every` | integer | `10` | With `--view iterations`: one frame every k iterations |
| `--max-steps` | integer | `50` | With `--view rollout`: maximum length of the run |
| `--seed` | integer | `0` | Random seed for the rollout outcomes |

```bash
python demo.py mdp --config config_demo.json --algo vi --gamma 0.95
python demo.py mdp --config config_demo.json --algo pi --view iterations --every 5
python demo.py mdp --config config_demo.json --view rollout --seed 3 --max-steps 80
```

---

## Using the page

| Control | Key | Action |
|---|---|---|
| ← / → buttons | `←` `→` | Previous / next step |
| ▶ button | `Space` | Play / pause |
| | `Home` `End` | First / last step |
| ⟲ / ⟳ buttons | `Q` `E` | Rotate the map |

Each step shows the acting runner, the action (`WALK`, `JUMP`, `LOW_WALL`, `END_TURN`, …) and its
destination, the path cost so far, every runner's stamina, and the checkpoints done so far.

The page is a single self-contained HTML file (the run's data is embedded in it), so it can be
opened again later or sent to someone without running Python.
