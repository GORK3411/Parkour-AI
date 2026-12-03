# Parkour AI — project context

University group project (AI master's course, ESIB/USJ, 2026-2027). One world, a parkour height-map course, is modelled with four lenses: **search**, **adversarial search**, **MDP**, and **RL** (bonus). Rules version 3 (Nov 20, 2026).

## Code rules (from the course brief — must be respected)

- **Python 3.** Allowed libraries: `numpy`, `pandas`, `matplotlib`, `pytest`. Nothing else.
- **Forbidden:** any library that implements the course algorithms (aima-python, simpleai, networkx shortest paths, gymnasium/stable-baselines algorithms). Every algorithm is written by us.
- **Every world parameter** (map, costs, probabilities, rewards, depths, stats, number of players) lives in a config file or a command-line flag, so it can be changed live during the demo. No magic numbers in the code.
- **Required files:**
  - `README.md`
  - a demo script with the parameters as flags, able to run each lens
  - an experiments script that regenerates every table and figure of the report with **fixed seeds**
  - tests
- **Required tests (minimum):**
  - UCS and A* return the optimal cost on a small instance (compare with an exhaustive solver)
  - alpha-beta returns the same root value as minimax
  - value iteration and policy iteration agree
- Every group member must be able to explain every line in the oral. Keep the code simple, readable and commented; prefer clarity over cleverness.

## What each lens must contain

| Lens | Required |
|---|---|
| Search | The five components; a justified, minimal state; the state-space size. DFS, BFS, UCS, greedy and A* as **one generic search** (goal test on removal, closed set). At least 2 admissible heuristics obtained by relaxation, and 1 inadmissible heuristic with a counterexample. Admissibility and consistency checked by code. Experiments on at least 2 instances. Largest instance: at least 10,000 reachable states, with A* expanding clearly fewer states than UCS (report both). |
| Adversarial | Players, turns, terminal test, utilities. Minimax, alpha-beta and expectimax, with a justified evaluation function and depth limit. A 2 × 2 experiment: our agent assumes an optimal or a random opponent × the opponent actually is optimal or random, with at least 30 games per cell. Node counts of minimax vs alpha-beta. |
| MDP | S, A, T, R, γ with justified numbers. Value iteration and policy iteration, with convergence shown. The optimal policy drawn on the map. A sweep of at least one parameter (noise, living reward, γ). The search plan executed in the stochastic world and compared with the MDP policy. Must be solvable exactly by value iteration (up to about 100,000 states). |
| RL (bonus) | The model hidden behind `reset()` and `step(action)`. Q-learning (or another course method), a learning curve, and a comparison with the value-iteration policy. |
| Across lenses | A side-by-side comparison of what each model decides in the same or a comparable situation, and what each one misses. |

---

# Game rules

## Map

Two `n × m` arrays in the config:

- `grid`: each cell value says what the cell is.
- `heights`: the ground height of every cell (ignored for pits). Kept separate so that goal and slippery cells can have any height.

| `grid` value | Meaning |
|---|---|
| `0` | Pit |
| `-1` | Goal |
| `≥ 1` | Ground |
| `0 < p < 1` | Slippery cell; a move onto it succeeds with probability `p` |

## Obstacles

Two arrays in the config, one per edge direction:

- `h_edges`, `n × (m − 1)`: `h_edges[r][c]` is the edge between `(r, c)` and `(r, c + 1)`.
- `v_edges`, `(n − 1) × m`: `v_edges[r][c]` is the edge between `(r, c)` and `(r + 1, c)`.

| Value | Meaning |
|---|---|
| `0` | Nothing |
| `1` | Low wall |
| `2` | Bars |

High walls are not stored: they appear between neighbouring cells of different heights.

Example, 3×3 map with a low wall between `(0,0)` and `(0,1)` and bars between `(1,1)` and `(2,1)`:

```json
"h_edges": [[1, 0], [0, 0], [0, 0]],
"v_edges": [[0, 0, 0], [0, 2, 0]]
```

## Player stats

Each player has its own stats, all set in the configuration.

| Stat | Meaning |
|---|---|
| `climb` | Max height difference the player can climb with a high wall |
| `max_stamina` | Stamina cap |
| `stamina` | Current stamina; spent on obstacles and jumps |
| `jump_length` | Used in the jump distance; must be at least 2 |
| `safe_drop` | Configurable. No move may land more than `safe_drop` levels lower. If below 2, no drop is possible. |

**Death:** if a failed jump drops the player more than `safe_drop` levels or into a pit, the player dies and is out. With a single player, the episode ends.

## Several players

- The number of players is set in the configuration, with no fixed limit.
- Players take turns one after another in a fixed order; a **round** is one turn for every player.
- A player cannot move onto a cell held by another player, except a chaser tagging a runner (game lens).
- Every extra player multiplies the state space: instances must stay small enough for the algorithms to finish.

## Actions

A **turn** is one walk, jump, drop or rest, **or** one chain of obstacles closed by `End turn`. An obstacle chain counts as a single turn.

| Action | Effect | Stamina cost | Ends turn |
|---|---|---|---|
| Walk | 1 cell, same height or 1 lower | 0 | Yes |
| Drop | To a neighbour 2 to `safe_drop` levels lower | 0 | Yes |
| Jump | Up to `(h_src − h_dst) + jump_length` cells; landing height = current − 1, same, or + 1 | `2 × distance`, then −1 if down, +0 if same, +1 if up | Yes |
| Rest | Stay in place | Recover 2 in total | Yes |
| Low wall | Cross to the next cell | 1 | No (chains) |
| Bars | Move 2 cells; can cross gaps and pits | 1 | No (chains) |
| High wall | Climb to a neighbour up to `climb` levels higher | 2 | No (chains) |
| End turn | Stop a chain of obstacles; only available mid-turn (after an obstacle) | 0 | Yes |

Example (`jump_length = 2`): from height 3 down to height 2, the jump reaches `(3 − 2) + 2 = 3` cells and costs `2 × 3 − 1 = 5` stamina.

Movement details (decided Nov 21, 2026):

- **Jump:** a straight line in any of the **8 directions** (orthogonal and diagonal), over at least 2 cells. Distance = max(row gap, column gap).
- **Jump blocking:** a jump is blocked by any cell in between that is **higher than the takeoff cell**, and by a **low wall or bars** on any crossed edge. Pits and lower cells in between do not block.
  - Diagonal step (assumption, easy to change): no edge lies between diagonal cells, so a diagonal step is blocked only if **both** L-shaped routes around the corner cross a low wall or bars.
- **Walk and drop:** not possible across an edge with a low wall or bars.
- **Bars:** the bars are the edge between the current cell and the middle cell; the player lands 2 cells away in a straight line. The middle cell may be a pit or held by another player.
- **High wall:** depends only on heights (`1 ≤ h_dst − h ≤ climb`).
- Every move lands inside the map, not in a pit, not on a cell held by another player, and at most `max(1, safe_drop)` levels lower.

## Turn rules

- A turn ends when the player walks, jumps, drops, rests or takes `End turn`. After an obstacle, `End turn` is the only way to stop the chain, and it is forced when the player cannot pay for the next obstacle.
- Walking and using obstacles in the same turn is not allowed.
- At the end of each turn the player gains +1 stamina, up to `max_stamina` (so a rest gives +2 in total).
- An action the player cannot pay for cannot be done.
- Low walls and bars cannot be used if the cell on the other side is higher than the current cell.
- Going up by 1 always needs a high wall.
- **Reaching a goal** (a checkpoint, the finish or the MDP goal): the player must be on the goal cell and **not in a chain**. Being on it mid-chain, or passing over it with bars, does not count.

Turn flow:

```
start of turn → choose action
  ├─ walk / jump / drop / rest → end of turn (+1 stamina)
  └─ obstacle → cross it (pay 1, or 2 for high wall)
                  → chain again?  yes → cross next obstacle
                                   no, or cannot pay → End turn action → end of turn (+1 stamina)
```

---

# Lenses

## Search (deterministic)

- **Runners:** any number `R`, set in the configuration, working together; they take turns in a fixed order.
- **Goal:** every checkpoint is done. A checkpoint is done as soon as **any** runner reaches it (on its cell and not in a chain), and it stays done. This also means the last turn is always paid for.
- **State:** each runner's position and current stamina, the set of checkpoints done, which runner is acting, and a mid-turn flag (only the acting runner can be mid-turn).
- **State space:** `(n·m × (max_stamina + 1))^R × R × 2 × 2^C` for `R` runners and `C` checkpoints.
  - 1 runner, 15×15 map, max stamina 5, 5 checkpoints: `225 × 6 × 1 × 2 × 32 ≈ 86k`
  - 2 runners, 5×5 map, max stamina 3, 4 checkpoints: `(25 × 4)² × 2 × 2 × 16 = 640k`
- **Path cost:** total number of turns taken by all runners. Each action that ends a turn (walk, jump, drop, rest, `End turn`) costs 1; obstacles cost 0. So a whole chain plus its `End turn` costs 1.
- **Heuristics:** in a mid-turn state at least one more turn is owed (the `End turn`), so a heuristic may add 1 there and stay admissible.
- **Instance size:** UCS must still finish on the largest instance (it is compared with A*), which limits how many runners fit on a map.

## Game (adversarial, deterministic moves)

- **Teams:** `R` runners against `C` chasers; both teams can have several players, set in the configuration.
- **Turns:** each round, every runner takes one turn, then every chaser, in a fixed order. One player's turn is one ply (runners are MAX, chasers are MIN). The depth limit is counted in plies.
- Every player follows the same movement rules, with its own stats.
- **Tag:** a chaser ends a move on a runner's cell; that runner is out.
- **Runners win** if any runner reaches the finish (on its cell and not in a chain), or at least one runner is still free after `N` rounds. **Chasers win** if every runner is out.
- **Utility:** +1 for the winning team, −1 for the losing team.

## MDP (stochastic)

- **One runner** (justified simplification): each extra runner multiplies the states (2 runners ≈ 8k² ≈ 65M), far beyond the ~100k that value iteration can solve; and an opponent that makes choices would turn it into a stochastic game, not an MDP.
- **Slippery cell:** any action landing on it may fail. The move still happens, but the player loses the next turn; mid-chain, the chain breaks.
- **Jump:** fails more often the longer it is. On failure, the player falls on one of the cells along the jump, with higher chances near the end. A fall of more than `safe_drop` levels or into a pit kills the player.
- **High wall:** fails more often when stamina is low.
- **Chains:** each extra obstacle in a chain adds +10 percentage points of failure (e.g. 20% → 30% → 40%).
- **State:** position, current stamina, chain counter; single goal. `225 × 6 × 6 ≈ 8k` states. The chain counter resets at `End turn`.
- **Goal:** reached only on the goal cell with the chain counter at 0 (not in a chain).
- Only a fall into a pit or of more than `safe_drop` levels kills the player.

---

# Code structure

One shared rules package, `rules/`, implements the movement rules once. Each lens only adds its own goal or terminal test, its own state and its own algorithms, so changing a value in the configuration changes every lens at once.

`rules/__init__.py` re-exports everything, so lenses write `rules.apply(...)`. Imports go one way only: `actions → world → effects → moves`.

| File | Contents |
|---|---|
| `rules/actions.py` | `Kind`, `Action` |
| `rules/world.py` | `World` (`grid`, `heights`, `h_edges`, `v_edges`, `probs`), `load_config`, cell and edge helpers (`height`, `edge`, `neighbours`, `is_pit`, …) |
| `rules/effects.py` | `stamina_cost`, `can_pay`, `apply`, `end_turn`, `at_goal` |
| `rules/moves.py` | `legal_actions`, `must_end_turn`, one generator per action kind |
| `rules/render.py` | `render` (the only file that imports matplotlib) |

`World.probs` holds only the rule-wide failure probabilities (jump by distance, high wall at low stamina, chain penalty, where a failed jump lands), used by MDP / RL. Per-cell slippery probabilities stay in `grid`.

Player stats live in `player.Player`, the per-move player state in `player.PlayerState` (`pos`, `stamina`, `chain`).

## Actions

An action is a small, immutable intent: what kind of move it is and where it lands.

```python
from dataclasses import dataclass
from enum import Enum

class Kind(Enum):
    WALK = "walk"; DROP = "drop"; JUMP = "jump"; REST = "rest"
    LOW_WALL = "low_wall"; BARS = "bars"; HIGH_WALL = "high_wall"
    END_TURN = "end_turn"    # closes an obstacle chain

@dataclass(frozen=True)       # hashable: closed sets, Q-tables, policies
class Action:
    kind: Kind
    dest: tuple[int, int] | None = None   # None for REST and END_TURN

    @property
    def ends_turn(self) -> bool:
        return self.kind not in (Kind.LOW_WALL, Kind.BARS, Kind.HIGH_WALL)
```

- **Destination, not direction:** a jump's distance and direction follow from the source and `dest`, so applying an action is trivial.
- **No cost inside the action:** stamina cost depends on heights and on the player's stats, so `rules.stamina_cost()` computes it from the configuration.
- **One obstacle per action:** a chain is a sequence of obstacle actions closed by `END_TURN`. While mid-turn, only obstacles or `END_TURN` are legal, so walking and obstacles never mix; the MDP can break a chain at any step.
- **No player inside the action:** the state says which player is acting.

## Player state and lens states

The rules functions work on one player's state, `pstate` = (position, current stamina, mid-turn flag or chain counter), plus the set of cells held by other players (shared-cells rule). Each lens wraps it in its own state:

- **Search:** every runner's `pstate`, checkpoints done, acting runner.
- **Game:** every runner's and chaser's `pstate`, who is out, acting player, round number.
- **MDP / RL:** one runner's `pstate` (with chain counter) and a "loses next turn" flag for slippery cells.
- **Goals:** a checkpoint is marked done, or the finish or MDP goal counted, only when the player is on the cell and not mid-turn, so `rules.at_goal(pstate, cell)` checks both.

```python
rules.legal_actions(pstate, occupied, stats, world) -> list[Action]
rules.apply(pstate, action, stats, world) -> pstate   # deterministic: Search, Game
rules.at_goal(pstate, cell) -> bool                   # on the cell and not in a chain
mdp.transitions(state, action) -> list[(prob, state)] # wraps apply, adds failures
env.step(action) -> (state, reward, done)             # RL: samples transitions
```

## Functions by lens

✓ same shared code · ≈ every lens has it, each writes its own version · blank = not used · hidden = used only inside `step()`, never by the agent · inside = called by `transitions` (MDP) or `step` (RL)

| Function | Search | Game | MDP | RL |
|---|---|---|---|---|
| **Shared rules (`rules/`)** | | | | |
| `load_config()` map, stats, probabilities | ✓ | ✓ | ✓ | ✓ |
| `legal_actions(pstate, occupied, stats, world)` | ✓ | ✓ | ✓ | ✓ |
| `apply(pstate, action, stats, world)` deterministic | ✓ | ✓ | ✓ inside | ✓ inside |
| `stamina_cost(pstate, action, stats, world)` | ✓ | ✓ | ✓ | ✓ |
| `end_turn(pstate)` +1 stamina (rest +2), reset chain | ✓ | ✓ | ✓ | ✓ |
| `at_goal(pstate, cell)` on the cell and not in a chain | ✓ | ✓ | ✓ | ✓ |
| `render(map, path or policy)` | ✓ | ✓ | ✓ | ✓ |
| **Same name, own version** | | | | |
| `initial_state()` | ≈ | ≈ | ≈ | ≈ |
| `is_goal` / `is_terminal` | ≈ all checkpoints done | ≈ finish, all out, N rounds | ≈ goal or death | ≈ as MDP |
| `next_player(state)` | ≈ runner order | ≈ runners → chasers | | |
| `enumerate_states()` | ≈ size count | | ≈ for VI | |
| **Search only** | | | | |
| `step_cost()` 1 per turn-ending action, 0 per obstacle | ✓ | | | |
| `graph_search(frontier)` DFS, BFS, UCS, greedy, A* | ✓ | | | |
| `h_admissible_1`, `h_admissible_2`, `h_inadmissible` | ✓ | | | |
| `check_admissible`, `check_consistent` | ✓ | | | |
| **Game only** | | | | |
| `tag(state)` chaser on a runner's cell, runner out | | ✓ | | |
| `utility(state)` ±1 per team | | ✓ | | |
| `evaluate(state)` evaluation at the depth limit | | ✓ | | |
| `minimax`, `alphabeta`, `expectimax` + node counter | | ✓ | | |
| `random_opponent`, `optimal_opponent` (2 × 2) | | ✓ | | |
| **MDP only** | | | | |
| `fail_prob(pstate, action)` slip, jump length, wall, chain | | | ✓ | hidden |
| `transitions(s, a)` → [(p, s')] | | | ✓ | hidden |
| `is_dead(pstate)` pit or fall past `safe_drop`; only failed moves kill | | | ✓ | hidden |
| `reward(s, a, s')`, `gamma` | | | ✓ | hidden |
| `value_iteration`, `policy_iteration`, `extract_policy(V)` | | | ✓ | |
| `simulate(plan or policy, seed)` | | | ✓ | ✓ |
| **RL only** | | | | |
| `reset()`, `step(a)` sample from `transitions` | | | | ✓ |
| `q_learning`, `epsilon_greedy`, learning curve | | | | ✓ |

---

# Still to decide

Do not invent values for these. Ask, or make them config parameters with a clearly marked placeholder default.

- [ ] Values: map size, `climb`, `max_stamina`, `jump_length` (≥ 2), `safe_drop`, number of checkpoints, number of runners and chasers per instance
- [ ] Failure probabilities: slippery cells, jumps by distance, high wall at low stamina
- [ ] What a failed high wall does (placeholder in `problems/mdp`: the runner stays, pays the stamina, the chain breaks; same for low walls and bars)
- [ ] MDP: where a failed jump lands (placeholder: linear weights toward the end), base failure of low walls / bars / high wall at normal stamina, rewards and γ (all placeholders in the config's `probs` and `mdp` blocks)
- [x] Jump direction and blocking: 8 directions; higher cells and walls in between block (see Movement details)
- [x] Obstacle storage: two arrays `h_edges` / `v_edges`; heights in a separate `heights` array
- [ ] Game: number of rounds `N`, chaser stats
- [ ] Search heuristics (two admissible by relaxation, one inadmissible)
