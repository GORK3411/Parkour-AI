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
| RL lens (bonus): env with `reset` / `step`, Q-learning, exact grading against value iteration | `problems/rl/`, `demo.py rl` | Done: `python demo.py rl --config mdp_cliff.json` |
| Demo (search, game, MDP)                                                                                                     | `demo.py`, `viewer_template.html`                               | Done: `python demo.py {search,game,mdp} ...` (see [DEMO.md](DEMO.md))             |
| Tests: rules, search, game (alpha-beta = minimax), MDP (VI and PI agree, transition model), RL (env, Q update, regret 0 on a deterministic map) | `tests/` | Done: `python -m pytest` (see [TESTING.md](TESTING.md)) |
| Experiments: search tables and figures                                                                                       | `experiments/experiment_search.py`                              | Done: writes `results/`                                                           |
| Experiments: game 2 × 2 (30 games per cell, node counts)                                                                     | `experiment_game.py`                                            | Done: `python experiment_game.py` (prints the results; not yet in `experiments/`) |
| Experiments: MDP (model, VI vs PI convergence, policy maps, γ / living reward / noise sweep, plan vs replan vs policy)       | `experiments/experiment_mdp.py`, maps `mdp_cliff.json`, `mdp_slippery.json` | Done: writes `results/` (about 3 min)                                  |
| Experiments: RL (learning curves, learned policy vs value iteration, living-reward flip) | `experiments/experiment_rl.py` | Done: writes `results/` (about 4 min) |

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
| `rl`      | dict        | Optional, RL lens only: training, exploration, seeds and evaluation settings (see section 5)                                                            |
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

Experiments (every MDP table and figure of the report, fixed seeds, written to `results/`):

```bash
python experiments/experiment_mdp.py                 # 1000 episodes per setting
python experiments/experiment_mdp.py --episodes 200  # faster
```

Every frame shows V (red heatmap and value) and π (arrows; dashed = jump, `R` = rest, `E` = end
turn) for the states with the same stamina, chain and skip flag as the runner in that frame.

---

## 5. The RL lens (`problems/rl/`, bonus)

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

The `rl` config block (in `mdp_cliff.json`, `mdp_slippery.json` and `tests/configs/mdp_tiny.json`;
all values are placeholders):

| Key | Meaning |
|---|---|
| `episodes`, `max_steps` | training episodes; time limit per episode (training and rollouts) |
| `step_size`, `alpha` | `"rescaled"` (1/(1+(1-gamma)N)), `"visits"` (1/N) or `"constant"` (alpha) |
| `compare_step_sizes` | step sizes drawn in the learning-curve figure |
| `epsilon_start`, `epsilon_end`, `epsilon_decay_episodes` | exploration schedule |
| `q_init` | Q of an action never tried |
| `world_seed`, `agent_seeds` | world randomness while training; exploration seeds (one run each) |
| `eval_every`, `eval_episodes`, `eval_seed` | regret every k episodes; rollouts for success / death rates |
| `theta_eval`, `theta_vi`, `eval_max_iter`, `regret_tolerance`, `tie_tolerance` | grading precision |
| `smoothing_window` | moving average of the training-return curve |
| `freq_samples`, `freq_tolerance` | tests only (in `mdp_tiny.json`) |

```python
from problems.mdp import load_mdp
from problems.rl import load_env, load_rl_settings, train, greedy_policy, optimal_policy, regret

rl = load_rl_settings("mdp_cliff.json")
env = load_env("mdp_cliff.json", rl["world_seed"])           # overrides as load_mdp: noise=..., living_reward=...
result = train(env, rl, seed=0)                              # result.Q, .returns, .outcomes, .env_steps
mdp = load_mdp("mdp_cliff.json")                             # the model: grading only
policy = greedy_policy(result, env, list(mdp.model()))
regret(mdp, policy, optimal_policy(mdp, rl["theta_vi"], rl["eval_max_iter"]), rl)   # (V_pi*, V_learned, regret)
```

Demo and experiments:

```bash
python demo.py rl --config mdp_cliff.json                          # train, then roll out the learned policy
python demo.py rl --config mdp_cliff.json --step-size constant     # see the constant-alpha effect
python demo.py rl --config mdp_slippery.json --episodes 500 --agent-seed 2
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
