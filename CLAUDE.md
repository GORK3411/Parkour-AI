# Parkour AI — project context

University group project (AI master's course, ESIB/USJ, 2026-2027). One world, a parkour height-map course, is modelled with four lenses: **search**, **adversarial search**, **MDP**, and **RL** (bonus). Rules version 2 (Nov 20, 2026).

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
  - UCS and A\* return the optimal cost on a small instance (compare with an exhaustive solver)
  - alpha-beta returns the same root value as minimax
  - value iteration and policy iteration agree
- Every group member must be able to explain every line in the oral. Keep the code simple, readable and commented; prefer clarity over cleverness.

## What each lens must contain

| Lens          | Required                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Search        | The five components; a justified, minimal state; the state-space size. DFS, BFS, UCS, greedy and A* as **one generic search** (goal test on removal, closed set). At least 2 admissible heuristics obtained by relaxation, and 1 inadmissible heuristic with a counterexample. Admissibility and consistency checked by code. Experiments on at least 2 instances. Largest instance: at least 10,000 reachable states, with A* expanding clearly fewer states than UCS (report both). |
| Adversarial   | Players, turns, terminal test, utilities. Minimax, alpha-beta and expectimax, with a justified evaluation function and depth limit. A 2 × 2 experiment: our agent assumes an optimal or a random opponent × the opponent actually is optimal or random, with at least 30 games per cell. Node counts of minimax vs alpha-beta.                                                                                                                                                        |
| MDP           | S, A, T, R, γ with justified numbers. Value iteration and policy iteration, with convergence shown. The optimal policy drawn on the map. A sweep of at least one parameter (noise, living reward, γ). The search plan executed in the stochastic world and compared with the MDP policy. Must be solvable exactly by value iteration (up to about 100,000 states).                                                                                                                    |
| RL (bonus)    | The model hidden behind `reset()` and `step(action)`. Q-learning (or another course method), a learning curve, and a comparison with the value-iteration policy.                                                                                                                                                                                                                                                                                                                      |
| Across lenses | A side-by-side comparison of what each model decides in the same or a comparable situation, and what each one misses.                                                                                                                                                                                                                                                                                                                                                                 |

---

# Game rules

## Map

An `n × m` array; each cell value says what the cell is.

| Value            | Meaning                                                     |
| ---------------- | ----------------------------------------------------------- |
| `0`              | Pit                                                         |
| `-1`             | Goal                                                        |
| positive integer | Ground height                                               |
| `0 < p < 1`      | Slippery cell; a move onto it succeeds with probability `p` |

## Obstacles

An `(n − 1) × (m − 1)` array; each value is the edge between two neighbouring cells of the map.

| Value | Meaning  |
| ----- | -------- |
| `0`   | Nothing  |
| `1`   | Low wall |
| `2`   | Bars     |

High walls are not stored: they appear between neighbouring cells of different heights.

## Player stats

Each player has its own stats, all set in the configuration.

| Stat          | Meaning                                                                                             |
| ------------- | --------------------------------------------------------------------------------------------------- |
| `climb`       | Max height difference the player can climb with a high wall                                         |
| `max_stamina` | Stamina cap                                                                                         |
| `stamina`     | Current stamina; spent on obstacles and jumps                                                       |
| `jump_length` | Used in the jump distance; must be at least 2                                                       |
| `safe_drop`   | Configurable. No move may land more than `safe_drop` levels lower. If below 2, no drop is possible. |

**Death:** if a failed jump drops the player more than `safe_drop` levels or into a pit, the player dies and is out. With a single player, the episode ends.

## Several players

- The number of players is set in the configuration, with no fixed limit.
- Players take turns one after another in a fixed order; a **round** is one turn for every player.
- A player cannot move onto a cell held by another player, except a chaser tagging a runner (game lens).
- Every extra player multiplies the state space: instances must stay small enough for the algorithms to finish.

## Actions

A **turn** is one walk, jump, drop or rest, **or** one chain of obstacles. An obstacle chain counts as a single turn.

| Action    | Effect                                                                                  | Stamina cost                                          | Ends turn   |
| --------- | --------------------------------------------------------------------------------------- | ----------------------------------------------------- | ----------- |
| Walk      | 1 cell, same height or 1 lower                                                          | 0                                                     | Yes         |
| Drop      | To a neighbour 2 to `safe_drop` levels lower                                            | 0                                                     | Yes         |
| Jump      | Up to `(h_src − h_dst) + jump_length` cells; landing height = current − 1, same, or + 1 | `2 × distance`, then −1 if down, +0 if same, +1 if up | Yes         |
| Rest      | Stay in place                                                                           | Recover 2 in total                                    | Yes         |
| Low wall  | Cross to the next cell                                                                  | 1                                                     | No (chains) |
| Bars      | Move 2 cells; can cross gaps and pits                                                   | 1                                                     | No (chains) |
| High wall | Climb to a neighbour up to `climb` levels higher                                        | 2                                                     | No (chains) |

Example (`jump_length = 2`): from height 3 down to height 2, the jump reaches `(3 − 2) + 2 = 3` cells and costs `2 × 3 − 1 = 5` stamina.

## Turn rules

- A turn ends when the player walks, jumps, drops or rests, stops using obstacles, or cannot pay for the next obstacle.
- Walking and using obstacles in the same turn is not allowed.
- At the end of each turn the player gains +1 stamina, up to `max_stamina` (so a rest gives +2 in total).
- An action the player cannot pay for cannot be done.
- Low walls and bars cannot be used if the cell on the other side is higher than the current cell.
- Going up by 1 always needs a high wall.

Turn flow:

```
start of turn → choose action
  ├─ walk / jump / drop / rest → end of turn (+1 stamina)
  └─ obstacle → cross it (pay 1, or 2 for high wall)
                  → chain again?  yes → cross next obstacle
                                   no, or cannot pay → end of turn (+1 stamina)
```

---

# Lenses

## Search (deterministic)

- **Runners:** any number `R`, set in the configuration, working together; they take turns in a fixed order.
- **Goal:** every checkpoint is visited by at least one runner.
- **State:** each runner's position and current stamina, the set of checkpoints visited, which runner is acting, and a mid-turn flag (only the acting runner can be mid-turn).
- **State space:** `(n·m × (max_stamina + 1))^R × R × 2 × 2^C` for `R` runners and `C` checkpoints.
  - 1 runner, 15×15 map, max stamina 5, 5 checkpoints: `225 × 6 × 1 × 2 × 32 ≈ 86k`
  - 2 runners, 5×5 map, max stamina 3, 4 checkpoints: `(25 × 4)² × 2 × 2 × 16 = 640k`
- **Path cost:** total number of turns taken by all runners; an obstacle chain counts as 1 turn.
- **Instance size:** UCS must still finish on the largest instance (it is compared with A\*), which limits how many runners fit on a map.

## Game (adversarial, deterministic moves)

- **Teams:** `R` runners against `C` chasers, both set in the configuration.
- **Turns:** each round, every runner takes one turn, then every chaser, in a fixed order. One player's turn is one ply (runners are MAX, chasers are MIN). The depth limit is counted in plies.
- Every player follows the same movement rules, with its own stats.
- **Tag:** a chaser ends a move on a runner's cell; that runner is out.
- **Runners win** if any runner reaches the finish, or at least one runner is still free after `N` rounds. **Chasers win** if every runner is out.
- **Utility:** +1 for the winning team, −1 for the losing team.

## MDP (stochastic)

- **One runner** (justified simplification): each extra runner multiplies the states (2 runners ≈ 8k² ≈ 65M), far beyond the ~100k that value iteration can solve; and an opponent that makes choices would turn it into a stochastic game, not an MDP.
- **Slippery cell:** any action landing on it may fail. The move still happens, but the player loses the next turn; mid-chain, the chain breaks.
- **Jump:** fails more often the longer it is. On failure, the player falls on one of the cells along the jump, with higher chances near the end. A fall of more than `safe_drop` levels or into a pit kills the player.
- **High wall:** fails more often when stamina is low.
- **Chains:** each extra obstacle in a chain adds +10 percentage points of failure (e.g. 20% → 30% → 40%).
- **State:** position, current stamina, chain counter; single goal. `225 × 6 × 6 ≈ 8k` states.
- Only a fall into a pit or of more than `safe_drop` levels kills the player.

---

# Still to decide

Do not invent values for these. Ask, or make them config parameters with a clearly marked placeholder default.

- [ ] Values: map size, `climb`, `max_stamina`, `jump_length` (≥ 2), `safe_drop`, number of checkpoints, number of runners and chasers per instance
- [ ] Failure probabilities: slippery cells, jumps by distance, high wall at low stamina
- [ ] What a failed high wall does
- [ ] Jump direction (straight lines only?) and whether walls or higher cells in between block a jump
- [ ] Game: number of rounds `N`, chaser stats
- [ ] Search heuristics (two admissible by relaxation, one inadmissible)
