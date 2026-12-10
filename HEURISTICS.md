# Search heuristics

All heuristics live in [problems/search/heuristics.py](problems/search/heuristics.py), as methods of
the `Heuristics` class. They are used by greedy and A* (`--heuristic` flag in [demo.py](demo.py)).

| Heuristic | Idea | Admissible | Consistent |
|---|---|---|---|
| `h_admissible_1` | Count of checkpoints left | Yes | Yes |
| `h_admissible_2` | Distance / max cells per turn | Yes | Yes |
| `h_admissible_3` | Min turns on the real map, by BFS (and at least the count) | Yes | Yes |
| `h_inadmissible` | Sum of raw distances in cells | **No** | **No** |

## Reminders

- **Path cost** = number of turns taken by all runners. A turn-ending action (walk, jump, drop,
  rest, `END_TURN`) costs 1, and an obstacle (low wall, bars, high wall) costs 0.
- **h\*(s)** = the true optimal cost from `s` to a goal.
- **Admissible:** `h(s) ≤ h*(s)` for every state. A* with a tree search is then optimal.
- **Consistent:** `h(s) ≤ c(s, a, s') + h(s')` on every edge, and `h(goal) = 0`.
  A* with a **closed set** (our `graph_search`) needs this to stay optimal. Consistent implies
  admissible.
- Every heuristic here is a **relaxation**. `h_admissible_1/2` ignore heights, walls, pits and
  the other runners, and keep only how far a runner can get per turn. `h_admissible_3` keeps the
  real map and moves, and drops stamina limits, the other runners and the checkpoint order.

### Notation

| Symbol | Meaning |
|---|---|
| `d(r, c)` | Distance from runner `r` to checkpoint `c` (Chebyshev, see below) |
| `s_r` | Runner `r`'s current stamina |
| `S_r` | Runner `r`'s `max_stamina` |
| `D_r` | `max(jump_length_r + 1, 2 · S_r)`: the most cells runner `r` can cover in one turn |

Each runner has its own stats, so `D_r` is computed per runner.

### The distance: Chebyshev, not Manhattan

`distance(a, b) = max(|Δrow|, |Δcol|)`.

Jumps go in **8 directions**, so one diagonal jump of 2 cells moves 2 rows and 2 columns.
Manhattan would count it as 4 cells and over-estimate, which can break admissibility.
Chebyshev counts it as 2, which is right.

If jumps ever become orthogonal only, change `distance()` to return `manhattan(a, b)`; the test
`test_diagonal_jumps_exist_so_distance_is_chebyshev` is there to catch that.

### The "max over checkpoints, min over runners" pattern

`h_admissible_2` and `h_admissible_3` both have this shape:

```
h(s) = max over unvisited checkpoints c  of  min over runners r  of  turns(r, c)
```

- **min over runners:** any runner may complete `c`, so the closest (best) runner gives the lower
  bound for that checkpoint.
- **max over checkpoints:** every checkpoint must be done, so the hardest one is a lower bound
  for the whole remaining cost.

We take the max, **not the sum**: summing would count twice the stretch shared by two checkpoints
on the same route, and it is not admissible (see `h_inadmissible`).

---

## 1. `h_admissible_1`: count

```
h1(s) = number of checkpoints not done yet
```

**Relaxation:** every checkpoint is one turn away from some runner.

**Why admissible.** A checkpoint is done only when a runner **ends a turn** on its cell (not
mid-chain). A turn ends on one cell, so each turn (cost 1) completes at most one checkpoint, and
an obstacle (cost 0) completes none. `k` checkpoints left need at least `k` turns.

**Why consistent.**
- Turn-ending action (cost 1): at most one checkpoint gets done, so `h1` drops by at most 1.
- Obstacle (cost 0): no checkpoint gets done (we are mid-chain), so `h1` does not change.

**When it would break.** If we added the "+1 in mid-turn states" bonus, it would **not** be
admissible: a runner mid-chain standing on the last checkpoint needs exactly 1 more turn
(`END_TURN`), but `1 + 1 = 2` would over-estimate.

**Strength.** Very weak: it ignores distance completely, so with 1 checkpoint it is 1 everywhere.
Its value is that it is trivially correct and can be combined with others (see `h_admissible_3`).

---

## 2. `h_admissible_2`: distance / D

```
not mid-turn:  turns(r, c) = ceil(d(r, c) / D_r)
mid-turn:      turns(r, c) = 1 + ceil(max(0, d(r, c) − 2 · s_r) / D_r)

h2(s) = max over unvisited c of min over runners r of turns(r, c)
```

**Relaxation:** the runner may move `D_r` cells in any direction every turn, through anything.

**Why `D_r` is the most cells per turn.**
- Walk or drop: 1 cell. Since `jump_length ≥ 2`, `1 < D_r`.
- Jump: reach is `(h_src − h_dst) + jump_length`, and a jump lands at most 1 level lower, so at
  most `jump_length + 1` cells.
- Obstacle chain: bars are the best obstacle (2 cells for 1 stamina). No stamina comes back
  mid-turn, so a chain covers at most `2 · S_r` cells.

So runner `r` needs at least `ceil(d / D_r)` turns to stand on `c`: **admissible**.

**Mid-turn term.** The rest of the chain covers at most `2 · s_r` cells (the stamina left), then
`END_TURN` costs 1, then each turn covers at most `D_r` cells.

**Why consistent.**
- Turn-ending action (cost 1), not mid-turn: `d` drops by at most `D_r`, so `ceil(d / D_r)` drops
  by at most 1.
- Starting a chain (cost 0): one bars move gives `d' ≥ d − 2` and `s' = s − 1 ≤ S − 1`, so
  `d' − 2s' ≥ d − 2S ≥ d − D`, and `1 + ceil((d − D) / D) = ceil(d / D)`: `h` does not drop.
- Continuing a chain (cost 0): each obstacle moves at most 2 cells per stamina point paid, so
  `d − 2s` never decreases: `h` does not drop.
- `END_TURN` (cost 1): `2 · s ≤ 2 · S ≤ D`, so the term drops by at most 1.
- When a checkpoint gets done, its term was 0 (a runner is standing on it), so removing it from
  the max changes nothing.

**When it would break.** Without the mid-turn term (plain `ceil(d / D_r)` everywhere) it is still
**admissible but not consistent**: an obstacle onto the last checkpoint takes `h` from 1 to 0 at
cost 0, while `END_TURN` is still owed. With a closed set, A* could then return a non-optimal path.

**Strength.** Good on big open maps where distance dominates. Weak when `D_r` is large (big
`max_stamina`): `2 · S` cells per turn is very optimistic, since a real turn rarely uses a full
bars chain.

---

## 3. `h_inadmissible`: raw distance

```
h_bad(s) = sum over unvisited c of min over runners r of d(r, c)      (in cells)
```

**Not admissible, for two reasons:**
1. It counts **cells, not turns**, but one turn can cover several cells (a jump, a bars chain).
2. It **sums** over checkpoints that may lie on the same route: on the way to the far one, the
   runner passes the near one, so that stretch is counted twice.

**Counterexample** ([tests/configs/search_test.json](tests/configs/search_test.json)):
runner on `(0, 0)` with stamina 3, checkpoint `(0, 5)`.

- `h_bad = d((0, 0), (0, 5)) = 5`
- `h* = 2` turns: a walk to `(0, 1)`, then one chain of two bars over the pits to `(0, 5)`
  and `END_TURN`.
- `5 > 2`: it over-estimates.

Since it is not admissible, it is not consistent either. A* with it can return a non-optimal
path, but it usually expands far fewer states. `python experiments/experiment_search.py` shows both on
the experiment maps (`results/search_*_algorithms.csv`): on the medium map A* with it finds
cost 20 instead of 18 but expands 303 states instead of about 3,300.

---

## 4. `h_admissible_3`: BFS turn distance

```
not mid-turn:  turns(r, c) = T_r(c, pos_r)
mid-turn:      turns(r, c) = 1 + min over B in E_r(pos_r, s_r) of T_r(c, B)

h3(s) = max( h1(s),  max over unvisited c of min over runners r of turns(r, c) )
```

### Notation

| Symbol | Meaning |
|---|---|
| `r` | A runner |
| `c` | An unvisited checkpoint (a cell) |
| `x` | Any non-pit cell of the map |
| `pos_r` | Runner `r`'s current cell |
| `s_r` | Runner `r`'s current stamina (as in the general notation) |
| `T_r(c, x)` | The min number of turns runner `r` needs to **end a turn** on `c`, starting from cell `x` with full stamina, in the relaxed problem below. Read from the BFS tables; `0` if `x = c`; `math.inf` if `c` cannot be reached from `x` |
| `E_r(x, s)` | The set of cells where runner `r` can **end the current turn** when it is mid-turn on `x` with stamina `s`: every cell the rest of the chain can reach, followed by `END_TURN`. `x` itself is always in it (`END_TURN` right away) |
| `B` | One cell of `E_r(pos_r, s_r)`: a cell where the current turn could end |
| `turns(r, c)` | The lower bound on the turns runner `r` needs to complete `c` |
| `1 +` (mid-turn) | The `END_TURN` still owed: the rest of the chain costs 0, then ending the turn costs 1 |
| `h1(s)` | `h_admissible_1`, the number of unvisited checkpoints |

So the mid-turn line reads: "end the current turn (cost 1) on the best cell `B` the chain can
still reach, then follow the table from `B` to `c`".

`h3 = math.inf` when no runner can reach some checkpoint (the goal is then unreachable).

**Relaxed problem.**
- **Kept:** the real map (walls, pits, heights) and the real move rules (walk, drop, jump,
  obstacle chains) with each runner's own stats; cost = 1 per turn.
- **Dropped:** (1) every turn starts with **full** stamina (`max_stamina`); (2) the other runners
  don't exist; (3) each checkpoint is solved on its own (the order between checkpoints is ignored).

No move is ever **removed**: removing one would make the relaxed problem harder than the real
one and break admissibility.

**Precomputation** (once per problem, on first use, `precompute_turn_tables`):
1. **One-turn edges.** For each non-pit cell `A`, a fake state with only runner `r` on `A`,
   stamina `max_stamina`, not mid-turn. With the real successor function (`actions` / `result`
   of a single-runner `SearchProblem` with no checkpoints), follow the obstacles (cost 0) until
   a turn-ending action; every cell `B` where the turn can end gives an edge `A → B` of cost 1.
2. Moves are not symmetric (a drop cannot be undone), so the edges are **reversed**.
3. One **BFS** from each checkpoint over the reversed edges gives `T_r(c, x)` for every cell `x`.

Runners with the same movement stats (`climb`, `max_stamina`, `jump_length`, `safe_drop`) share
one table. All four matter: `climb` sets the high walls, `safe_drop` the drops.

**Why admissible.** Each dropped rule only adds moves:
- more stamina never makes a move illegal (an action is legal when its cost ≤ stamina);
- other runners only **block** cells, they never make a move possible;
- doing one checkpoint at a time is easier than doing all of them.

So any real sequence of turns that brings runner `r` to end a turn on `c` is also a path in the
relaxed graph: `r` needs at least `T_r(c, pos_r)` of its own turns. The path cost counts every
runner's turns, so this is a lower bound, and the min over runners covers "any runner may do
`c`". Mid-turn, the current turn is the real one (actual position and stamina), and it still
costs 1 (`END_TURN`). The max with `h1` and the max over checkpoints keep it admissible (max of
lower bounds).

**Why consistent.** Look at the term of the acting runner `r` (the others do not move, and are
never mid-turn, so their terms do not change):

| Action | Cost | Term before → after | Why |
|---|---|---|---|
| Walk / drop / jump / rest, `A → B` | 1 | `T(A)` → `T(B)` | `A → B` is a one-turn edge, so `T(A) ≤ 1 + T(B)` |
| First obstacle, `A → A'` | 0 | `T(A)` → `1 + min over E(A', s') of T` | every `B` in `E(A', s')` is a one-turn neighbour of `A`, so `T(A) ≤ 1 + T(B)` |
| Next obstacle, `A → A'` | 0 | `1 + min over E(A, s)` → `1 + min over E(A', s')` | `E(A', s') ⊆ E(A, s)` (the chain from `A'` was already possible from `A`): the min cannot drop |
| `END_TURN` on `A` | 1 | `1 + min over E(A, s)` → `T(A)` | `A ∈ E(A, s)`, so the term drops by at most 1 |

When a checkpoint gets done, it leaves the max, but its term was at most 1 just before (the
runner ended a turn on it, `T = 0`), so `h` still drops by at most 1. `h1` is consistent, and
the max of consistent heuristics is consistent.

**When it would break.**
- If the precomputation started from **less** than full stamina, or skipped a kind of move,
  the relaxed graph would miss real moves: `T` could over-estimate.
- If the mid-turn term **dropped the +1**, an obstacle onto a checkpoint would take its term from
  1 to 0 at cost 0 while `END_TURN` is still owed: admissible, but **not consistent** (the same
  trap as in `h_admissible_2`). The +1 is what keeps the table and the chain in step.
- If the shared tables used fewer stats than the four above (e.g. only `jump_length` and
  `max_stamina`), two runners that differ only in `climb` would share one table. If it was built
  for the one with the smaller `climb`, the other would read a table missing its high-wall moves,
  and over-estimate.
- If the rules ever let another runner **help** (e.g. a boost from a teammate), dropping the
  other runners would no longer be a relaxation.

**Strength.** By far the strongest admissible heuristic here: it sees walls, pits and heights,
so it knows that a checkpoint 2 cells away behind a wall may take 4 turns. Measured with
`python compare_heuristics.py` (states expanded by A*, cost always equal to UCS):

| Map | UCS | best of `h1/h2` | `h3` | precomputation |
|---|---|---|---|---|
| `search_small.json` (5×5) | 326 | 302 | 217 | 3 ms, 142 edges, BFS visits 44 cells |
| `search_medium.json` (8×8) | 3,845 | 3,309 | 2,303 | 8 ms, 388 edges, BFS visits 216 cells |
| `search_large.json` (12×12) | 23,465 | 21,339 | 16,140 | 23 ms, 1,110 edges, BFS visits 645 cells |
| `config_demo.json` (5×5, 2 runners) | 1,009 | 554 | 125 | 8 ms, 2 tables, BFS visits 44 cells |

The precomputation costs a few milliseconds and is paid once. What still limits `h3` is the
**max over checkpoints** (dropped rule 3): on the large map it gives 8 at the start while
`h* = 30`, because the 5 checkpoints are far from each other and must be visited one after
the other. A tour-based bound (shortest order through the checkpoints) would be tighter but is
a much harder relaxed problem to solve.

---

## How we check it in code

| Function | What it does |
|---|---|
| `reachable_states(problem)` | BFS from the start: every reachable state |
| `true_cost(problem, state)` | `h*(state)` by running our own UCS from that state (cached) |
| `check_admissible(h, problem, max_states, seed)` | Every state where `h(s) > h*(s)`; on big maps, a fixed-seed random sample |
| `check_consistent(h, problem)` | Every edge where `h(s) > c + h(s')` |

Both checks return an empty list when the property holds.

On the experiment maps, [experiments/experiment_search.py](experiments/experiment_search.py) checks **every** reachable state
instead of a sample: it computes `h*` for all states at once (Dijkstra backwards from the
goals) and writes `results/search_<instance>_heuristic_checks.csv`.

Tests in [tests/test_search.py](tests/test_search.py) (see [TESTING.md](TESTING.md)):

- every heuristic is 0 in every goal state;
- `h_admissible_1/2/3` pass `check_admissible` and `check_consistent` on the test map, with 1 and with 2 runners;
- A* with each admissible heuristic finds the same cost as UCS;
- `h_admissible_3` matches hand-computed values (2 at the start, which is `h*`; 1 mid-chain),
  and is never below `h_admissible_1`;
- the counterexample above gives `h_inadmissible = 5` and `h* = 2`;
- `check_admissible` does catch `h_inadmissible`.

To compare the heuristics (states expanded, cost, time) against UCS:

```bash
python compare_heuristics.py
python compare_heuristics.py --configs search_small.json
```
