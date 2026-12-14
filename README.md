# Parkour-AI

AI master's group project (ESIB/USJ, 2026-2027). One parkour height-map course is modelled with four
lenses: **search**, **adversarial search**, **MDP** and **RL**. The full game rules and the plan for
each lens are in [CLAUDE.md](CLAUDE.md).

This README explains how to use what is implemented so far: the **config file**, the **player**
classes, the shared **rules** package and the **MDP** lens.

## Setup

- Python 3.10 or newer.
- Allowed libraries only: `numpy`, `pandas`, `matplotlib`, `pytest`.

```bash
pip install numpy pandas matplotlib pytest
```

Run every script from the repository root, because the modules import each other by top-level name
(`from player import ...`, `import rules`).

## Status

| Part                                                                                                                         | File(s)                                                         | State                                                                             |
| ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Config file                                                                                                                  | `config.json`                                                   | Done (all values are placeholders)                                                |
| Player stats and player state                                                                                                | `player.py`                                                     | Done                                                                              |
| Actions                                                                                                                      | `rules/actions.py`                                              | Done                                                                              |
| World, config loading, cell and edge helpers                                                                                 | `rules/world.py`                                                | Done                                                                              |
| Stamina costs and effects                                                                                                    | `rules/effects.py`                                              | Done                                                                              |
| Legal actions                                                                                                                | `rules/moves.py`                                                | Done                                                                              |
| Drawing the map                                                                                                              | `rules/render.py`                                               | Not implemented (`render` raises `NotImplementedError`)                           |
| Search lens state                                                                                                            | `problems/search/search_state.py`                               | Done                                                                              |
| Search problem, fringes, graph search                                                                                        | `problems/search/`                                              | Done                                                                              |
| Search heuristics, admissibility and consistency checks                                                                      | `problems/search/heuristics.py`                                 | Done                                                                              |
| Heuristic comparison (A\* with each heuristic vs UCS)                                                                        | `compare_heuristics.py`                                         | Done: `python compare_heuristics.py [--configs ...]`                              |
| Game lens: minimax, alpha-beta, expectimax                                                                                   | `problems/game/`                                                | Done                                                                              |
| MDP lens: model, value iteration, policy iteration, rollouts, plan vs policy                                                 | `problems/mdp/`                                                 | Done (failure rules and numbers are placeholders)                                 |
| RL lens                                                                                                                      |                                                                 | Not started                                                                       |
| Demo (search, game, MDP)                                                                                                     | `demo.py`, `viewer_template.html`                               | Done: `python demo.py {search,game,mdp} ...` (see [DEMO.md](DEMO.md))             |
| Tests: rules, search, game (alpha-beta = minimax), MDP (VI and PI agree, transition model); RL is a skipped TODO placeholder | `tests/`                                                        | Done: `python -m pytest` (see [TESTING.md](TESTING.md))                           |
| Experiments: search tables and figures                                                                                       | `experiments/experiment_search.py`                              | Done: writes `results/`                                                           |
| Experiments: game 2 × 2 (30 games per cell, node counts)                                                                     | `experiment_game.py`                                            | Done: `python experiment_game.py` (prints the results; not yet in `experiments/`) |
| Experiments: MDP (model, VI vs PI convergence, policy maps, γ / living reward / noise sweep, plan vs replan vs policy)       | `experiments/experiment_mdp.py`, maps `mdp_cliff.json`, `mdp_slippery.json` | Done: writes `results/` (about 3 min)                                  |
| Experiments: RL                                                                                                              | `experiments/experiment_rl.py`                                  | Empty file for now                                                                |

---

## 1. The config file

Every world parameter lives in a JSON file (`config.json` is a small 5×5 example). Change a value
there and every lens sees the change.

```json
{
  "grid":    [[1, 1, 1, 1, 1], ...],
  "heights": [[3, 3, 2, 2, 2], ...],
  "h_edges": [[0, 0, 0, 0], ...],
  "v_edges": [[0, 2, 0, 0, 0], ...],
  "probs":   {"jump_fail_base": 0.1, ...},
  "runners": [{"climb": 2, "max_stamina": 5, "jump_length": 2, "safe_drop": 2}],
  "chasers": [{"climb": 2, "max_stamina": 5, "jump_length": 2, "safe_drop": 2}]
}
```

| Key       | Shape       | Meaning                                                                                                                                                  |
| --------- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `grid`    | `n × m`     | Cell type: `0` pit, `-1` goal, `≥ 1` ground, `0 < p < 1` slippery (a move onto it succeeds with probability `p`)                                         |
| `heights` | `n × m`     | Ground height of every cell (ignored for pits)                                                                                                           |
| `h_edges` | `n × (m−1)` | `h_edges[r][c]` is the edge between `(r, c)` and `(r, c+1)`                                                                                              |
| `v_edges` | `(n−1) × m` | `v_edges[r][c]` is the edge between `(r, c)` and `(r+1, c)`                                                                                              |
| `probs`   | dict        | Rule-wide failure probabilities, only for the MDP / RL lenses (see section 4)                                                                            |
| `mdp`     | dict        | MDP rewards and discount: `goal_reward`, `death_reward`, `living_reward`, `gamma`, optional `goal` `[r, c]` (needed when the map has several `-1` cells) |
| `runners` | list        | One stats object per runner; the list length is the number of runners                                                                                    |
| `chasers` | list        | One stats object per chaser (game lens)                                                                                                                  |

Edge values: `0` nothing, `1` low wall, `2` bars. High walls are not stored: they exist wherever two
neighbouring cells have different heights.

`runners` and `chasers` can also be a single object instead of a list (it counts as one player).
Both are optional; a missing key gives an empty list.

Keys starting with `_` (such as `_comment`) are ignored, so you can use them for notes.

Wrong array shapes are caught at load time, e.g.
`ValueError: h_edges has shape (5, 3), expected (5, 4)`.

---

## 2. Players (`player.py`)

A player has two parts: stats that never change, and a state that changes after every move.

### `Player`: fixed stats

```python
from player import Player

stats = Player(climb=2, max_stamina=5, jump_length=2, safe_drop=2)
stats.can_drop          # True: safe_drop >= 2, so drops are possible

# Or load every player of a role from the config:
runners = Player.from_file("config.json", "runners")   # list[Player]
chasers = Player.from_file("config.json", "chasers")
```

| Field         | Meaning                                                                           | Checked |
| ------------- | --------------------------------------------------------------------------------- | ------- |
| `climb`       | Max height difference climbable with a high wall                                  | `≥ 1`   |
| `max_stamina` | Stamina cap                                                                       | `≥ 0`   |
| `jump_length` | Used in the jump distance                                                         | `≥ 2`   |
| `safe_drop`   | No move may land more than `safe_drop` levels lower; below 2, no drop is possible | `≥ 0`   |

An invalid value raises a `ValueError` when the player is created.

### `PlayerState`: what changes from move to move

This is the `pstate` that every rules function works on.

```python
from player import PlayerState

s = PlayerState(pos=(0, 0), stamina=5)    # chain defaults to 0
s.mid_turn                                # False: not inside an obstacle chain
```

| Field     | Meaning                                                                 |
| --------- | ----------------------------------------------------------------------- |
| `pos`     | `(row, col)`                                                            |
| `stamina` | Current stamina, `0 … max_stamina`                                      |
| `chain`   | Number of obstacles crossed in the current turn; `0` means not mid-turn |

- `mid_turn` is `True` while `chain > 0`. Then only obstacles or `END_TURN` are legal.
- `as_flag()` returns a copy with `chain` collapsed to `0` or `1`. Search and Game only need to know
  _whether_ the player is mid-turn, so this keeps their state minimal. MDP / RL keep the full
  counter (each extra obstacle adds failure risk).
- `Player` and `PlayerState` are frozen dataclasses: they are hashable (usable in closed sets,
  Q-tables and policies) and never modified in place. Every rules function returns a new state.

---

## 3. The rules package (`rules/`)

The movement rules are written once and shared by every lens. Everything is re-exported from
`rules`, so you only need:

```python
import rules
from player import PlayerState
```

Every function takes the same arguments:

| Argument   | Type              | What it is                                                      |
| ---------- | ----------------- | --------------------------------------------------------------- |
| `pstate`   | `PlayerState`     | The acting player's state                                       |
| `action`   | `Action`          | The move to cost or apply                                       |
| `stats`    | `Player`          | The acting player's stats                                       |
| `world`    | `World`           | The map, from `load_config`                                     |
| `occupied` | `set[(row, col)]` | Cells held by the **other** players (they cannot be moved onto) |

### 3.1 Loading the world

```python
world, runners, chasers = rules.load_config("config.json")

world.shape      # (n, m)
world.grid       # numpy arrays: grid, heights, h_edges, v_edges
world.probs      # dict from the config
```

### 3.2 Actions

An action is an immutable intent: what kind of move, and where it lands.

```python
rules.Kind.WALK, rules.Kind.DROP, rules.Kind.JUMP, rules.Kind.REST,
rules.Kind.LOW_WALL, rules.Kind.BARS, rules.Kind.HIGH_WALL, rules.Kind.END_TURN

a = rules.Action(rules.Kind.JUMP, (2, 0))   # dest is a cell
r = rules.Action(rules.Kind.REST)           # dest is None for REST and END_TURN
a.ends_turn                                 # False only for LOW_WALL, BARS, HIGH_WALL
```

An action carries no cost and no player: the cost is computed by `stamina_cost`, and the lens state
knows who is acting.

### 3.3 Legal actions

```python
s = PlayerState(pos=(0, 0), stamina=5)
actions = rules.legal_actions(s, occupied=set(), stats=runners[0], world=world)
```

On `config.json` this returns:

```
walk (1, 0)   walk (0, 1)
jump (2, 0)   jump (3, 0)   jump (0, 2)   jump (0, 3)   jump (2, 2)
rest
```

- Not mid-turn: walks, drops, jumps, obstacles and rest.
- Mid-turn: only obstacles and `END_TURN`.
- Every returned action is affordable and lands inside the map, not in a pit, not on an occupied
  cell, and not too low. An action you cannot pay for is never returned.

`rules.must_end_turn(pstate, occupied, stats, world)` is `True` when the player is mid-turn and can
pay for no further obstacle, so `END_TURN` is the only choice.

One generator exists per action kind, if you only want some of them: `walk_actions`,
`drop_actions`, `jump_actions`, `low_wall_actions`, `bars_actions`, `high_wall_actions` (all take
`pstate, occupied, stats, world`), plus `rest_action(pstate)` and `end_turn_action(pstate)` (the
latter returns `None` when not mid-turn).

### 3.4 Costs and effects

```python
rules.stamina_cost(s, action, stats, world)  # int
rules.can_pay(s, action, stats, world)       # cost <= current stamina
s2 = rules.apply(s, action, stats, world)    # new PlayerState
```

Costs: walk, drop, rest and `END_TURN` cost 0; low wall and bars 1; high wall 2;
jump `2 × distance`, then −1 if landing lower, +0 if same height, +1 if higher.

`apply` is deterministic and assumes the action is legal (it does not check). It:

1. moves the player to `dest` and pays the stamina;
2. for an obstacle: adds 1 to `chain` (the turn goes on);
3. for a turn-ending action: calls `end_turn` (+1 stamina, +2 for a rest, capped at `max_stamina`;
   `chain` back to 0).

`rules.end_turn(pstate, stats, rested=False)` can also be called on its own.

`rules.at_goal(pstate, cell)` is `True` only if the player is on `cell` **and** not mid-turn. Use it
for checkpoints, the finish and the MDP goal.

### 3.5 Cell and edge helpers

| Function                         | Returns                                                                       |
| -------------------------------- | ----------------------------------------------------------------------------- |
| `in_bounds(world, cell)`         | Cell is inside the map                                                        |
| `neighbours(world, cell)`        | Up to 4 orthogonal neighbours inside the map                                  |
| `is_pit(world, cell)`            | Grid value `0`                                                                |
| `is_goal_cell(world, cell)`      | Grid value `-1`                                                               |
| `is_slippery(world, cell)`       | Grid value strictly between 0 and 1                                           |
| `slip_success_prob(world, cell)` | `p` for a slippery cell, `1.0` otherwise                                      |
| `height(world, cell)`            | Ground height from `heights`                                                  |
| `edge(world, a, b)`              | `0`, `1` or `2` between orthogonal neighbours (raises `ValueError` otherwise) |
| `has_high_wall(world, a, b)`     | The two neighbours have different heights                                     |
| `is_free(cell, occupied)`        | No other player on the cell                                                   |

### 3.6 Full example: an obstacle chain

On `config.json`, there are bars between `(0, 1)` and `(1, 1)`, and `(1, 1)` is a pit. The runner
swings over the pit to `(2, 1)`, then closes the chain:

```python
import rules
from player import PlayerState

world, runners, _ = rules.load_config("config.json")
stats = runners[0]

s = PlayerState(pos=(0, 1), stamina=5)
bars = rules.Action(rules.Kind.BARS, (2, 1))
assert bars in rules.legal_actions(s, set(), stats, world)

s = rules.apply(s, bars, stats, world)
# PlayerState(pos=(2, 1), stamina=4, chain=1): paid 1, still mid-turn
rules.at_goal(s, (2, 1))                          # False: mid-turn does not count
rules.legal_actions(s, set(), stats, world)       # [END_TURN]: no other obstacle here
rules.must_end_turn(s, set(), stats, world)       # True

s = rules.apply(s, rules.Action(rules.Kind.END_TURN), stats, world)
# PlayerState(pos=(2, 1), stamina=5, chain=0): +1 at end of turn
rules.at_goal(s, (2, 1))                          # True
```

### 3.7 Several players

The rules only ever see one player. For several players, the lens keeps one `PlayerState` per
player, picks the acting one, and passes the other players' positions as `occupied`:

```python
others = {(1, 0)}                                  # another runner stands here
rules.legal_actions(s, others, stats, world)       # no move onto (1, 0) any more
```

The search lens already does this in `problems/search/search_state.py`: `SearchState` holds every
runner's `PlayerState`, the checkpoints done (as a bitmask) and the acting runner, with
`state.current`, `state.occupied()`, `state.with_current(pstate)` and `state.next_runner()`.

---

## 4. The MDP lens (`problems/mdp/`)

One runner (the first in `runners`) in the stochastic world. **Every probability, reward and
failure rule below is a placeholder** until the group decides them (see "Still to decide" in
CLAUDE.md); they are all read from the config.

| Part | Where                                                  | What                                                                     |
| ---- | ------------------------------------------------------ | ------------------------------------------------------------------------ |
| S    | `MDPState(pos, stamina, chain, skip)` + `GOAL`, `DEAD` | `chain` = obstacles crossed this turn, `skip` = slipped, loses next turn |
| A    | `MDP.actions`                                          | `rules.legal_actions`; in a `skip` state only `LOSE_TURN`                |
| T    | `MDP.transitions(s, a) -> [(p, s')]`                   | `rules.apply` for success, plus the failures below                       |
| R    | `MDP.reward(s, a, s')`                                 | `living_reward` per turn that ends, `+ goal_reward` / `+ death_reward`   |
| γ    | config `mdp.gamma` or `--gamma`                        |                                                                          |
| noise | config `mdp.noise` (default 1) or `--noise`           | Multiplies every failure and slip probability (capped at 1); 0 = deterministic world |

The demo flags `--gamma`, `--living-reward`, `--death-reward`, `--goal-reward` and `--noise`
override the config's `mdp` block (`load_mdp(path, gamma=..., living_reward=..., noise=...)` in code).

Failures (`probs` keys):

| Action                                    | Fails with                                                                               | On failure                                                                                                                                      |
| ----------------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Any move onto a slippery cell (value `p`) | `1 − p`                                                                                  | The move happens, the turn ends, the next turn is lost                                                                                          |
| Jump of distance `d`                      | `jump_fail_base + jump_fail_per_cell × (d − 2)`                                          | Falls on a cell between takeoff and landing, cell `k` with weight `k` (near the end is likelier). Pit or a fall of more than `safe_drop` → dead |
| High wall                                 | `high_wall_fail`, or `high_wall_fail_low_stamina` when stamina ≤ `low_stamina_threshold` | Stays, pays, chain breaks                                                                                                                       |
| Low wall / bars                           | `low_wall_fail` / `bars_fail`                                                            | Stays, pays, chain breaks                                                                                                                       |
| Any obstacle                              | `+ chain_penalty × obstacles already crossed this turn`                                  |                                                                                                                                                 |

```python
from problems.mdp import load_mdp, value_iteration, policy_iteration, search_plan, compare_plan_and_policy

mdp = load_mdp("config.json")                    # gamma from the config, or load_mdp(path, gamma=0.95)
vi = value_iteration(mdp, theta=1e-6, max_iter=1000)
pi = policy_iteration(mdp, theta=1e-6, max_iter=1000)
vi.V, vi.policy, vi.iterations, vi.history       # history: max |ΔV| per sweep (convergence)
plan = search_plan(mdp)                          # UCS plan in the deterministic world
compare_plan_and_policy(mdp, plan, vi.policy, episodes=500, seed=0, max_steps=100)
# -> rates for 'plan' (blind), 'replan' (searches again after any unexpected outcome) and 'policy'
```

Demo:

```bash
python demo.py mdp --config config.json                         # rollout of π, seed 0
python demo.py mdp --config config.json --algo pi --gamma 0.95 --seed 1
python demo.py mdp --config config.json --view iterations --every 2
python demo.py mdp --config mdp_cliff.json --living-reward -3   # costly turns: the policy takes the deadly short row
python demo.py mdp --config mdp_cliff.json --noise 2            # riskier world: the safe detour
```

On `mdp_cliff.json` the page has a **living reward selector**: the demo
solves the MDP once per value in the config's `mdp.demo_living_rewards` (or `--living-rewards -3 -1 -0.2`)
and the buttons (or keys 1, 2, 3) switch between the runs. `--living-reward X` gives a single run.
The same works for noise and gamma: `--noises 0 0.5 2` / `--gammas 0.5 0.9 0.99`, or the config's
`mdp.demo_noises` / `mdp.demo_gammas`. The page switches one parameter at a time. A single value
(`--noise 2`) fixes that parameter and the presets of another one are still shown.

Experiments (every MDP table and figure of the report, fixed seeds, written to `results/`):

```bash
python experiments/experiment_mdp.py                 # 1000 episodes per setting
python experiments/experiment_mdp.py --episodes 200  # faster
```

Every frame shows V (red heatmap and value) and π (arrows; dashed = jump, `R` = rest, `E` = end
turn) for the states with the same stamina, chain and skip flag as the runner in that frame.

### Demo maps for the parameter recap

Two maps show every row of the team's parameter recap (living reward, noise, gamma). Each one
switches between its presets in the page. `tests/test_mdp.py` checks every row by following the
optimal policy exactly (probabilities, not samples).

**`mdp_living_noise.json`** (9x15) has three ways to the goal. Pillars (height 4) are walls: they block jumps and cannot be climbed.

| Way | Turns | Death |
|---|---|---|
| Safe zigzag (rows 4, 2, 0), with bars over one pit | about 30 | 0% (a failed bars move leaves the runner in place) |
| Risky lane (row 6), stepping stones between 2-wide pit gaps | about 7 | about 35% |
| Death jump (row 8), one 12-cell jump over the chasm | 3 | 60% |

| Living reward (noise 1, gamma 0.9) | Policy |
|---|---|
| `1` and above (preset `2`) | never finishes: rests forever (`2 / (1 - 0.9) = 20` beats the goal's 10) |
| `0.9` to `-0.4` (preset `-0.2`) | the safe zigzag |
| `-0.5` to `-2.1` (preset `-1`) | the risky lane |
| `-2.2` and below (preset `-5`) | the death jump: dying beats walking |

| Noise (living reward -1, gamma 0.9) | Policy |
|---|---|
| `0` | the death jump, now safe: the shortest route, every jump included |
| `0.25` to `0.6` | the death jump (risky routes are worth it) |
| `0.7` to `1.25` | the risky lane |
| `1.5` to `9.75` | the safe zigzag |
| `10` | every jump and the bars always fail. With living reward -1 it stays alive forever (`-1 / 0.1 = -10` beats dying at -20). With -3 it gambles and dies about 70% of the time |

**`mdp_gamma.json`** (4x10) has two ways to the goal:
- **Short way:** walk, then one 4-cell jump that lands on the goal, about 5 turns, fails 20%.
- **Safe way:** a detour, about 10 turns.

The jump is the last move on purpose. Dying and arriving happen on the same turn, so gamma
discounts both the same way.

| Gamma | Living reward -1 | Living reward 0 |
|---|---|---|
| `0.01` | the short jump. Values are almost 0 except next to the goal: it barely sees it | the short jump |
| `0.5` | the short jump (impatient) | the short jump |
| `0.9` | the short jump (safe from 0.98) | the safe way (from 0.85) |
| `0.99` | the safe way (patient) | the safe way |
| `0.999` | the safe way | the safe way: route length hardly matters |

With a positive living reward and gamma 0.99, it never finishes.

What the maps show beyond the recap:
- **Gamma depends on the map.** On `mdp_living_noise.json` low gamma picks the SAFE zigzag, because
  its deaths come early and the goal comes late. Low gamma makes a death that comes soon weigh
  more than a goal that comes late. The recap's gamma rows hold when the risk sits right before
  the goal, as on `mdp_gamma.json`.
- **Gamma about 0:** the runner still heads for the goal on `mdp_gamma.json`, by a tiny margin. It
  only stops heading there (ties) when the goal is so far that the values round to 0, as on
  `mdp_living_noise.json`.
- **Noise 10:** a failed jump still lands on a cell along the jump. Over solid ground it carries the
  runner forward, which is how the gamble at living reward -3 sometimes reaches the goal.

```bash
python demo.py mdp --config mdp_living_noise.json                          # living reward presets 2, -0.2, -1, -5
python demo.py mdp --config mdp_living_noise.json --noises 0 0.5 2 10      # noise presets
python demo.py mdp --config mdp_living_noise.json --noise 10 --living-rewards -1 -3
python demo.py mdp --config mdp_gamma.json                                 # gamma presets 0.01, 0.5, 0.9, 0.99
python demo.py mdp --config mdp_gamma.json --living-reward 0 --gammas 0.5 0.9 0.999
python demo.py mdp --config mdp_gamma.json --living-reward 0.5 --gammas 0.9 0.99
```
