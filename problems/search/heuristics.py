"""Search heuristics, and the code that checks them (admissibility, consistency).

Path cost = number of turns taken by all runners: a turn-ending action (walk, jump, drop,
rest, END_TURN) costs 1, an obstacle costs 0. A heuristic h(state) estimates how many turns
are still needed before every checkpoint is done. Each one is a relaxation: h_admissible_1/2/3
ignore heights, walls, pits and the other runners, and keep only how far a runner can get per
turn; h_admissible_4 keeps the real map and moves, and drops stamina limits, the other runners
and the order between checkpoints.

Usage:
    hs = Heuristics(problem)
    goal, expanded = graph_search(problem, AStarFringe(hs.h_admissible_3))
    check_admissible(hs.h_admissible_3, problem)   # [] = never over-estimates
    check_consistent(hs.h_admissible_3, problem)   # [] = h(s) <= c + h(s') on every edge
"""
from __future__ import annotations

import copy
import functools
import math
import random
import time
from collections import deque

from player import Player, PlayerState, Pos
from problems.search.fringes import Heuristic, UCSFringe
from problems.search.search_problem import SearchProblem, graph_search
from problems.search.search_state import SearchState
from rules import Action, is_pit

# =============================================================================
# Rule constants used by the bounds below. They come from the rules table, not
# from the config, so they are the same on every instance.
# =============================================================================
MAX_JUMP_DROP = 1        # a jump lands at most 1 level lower, which adds 1 to its reach
CELLS_PER_STAMINA = 2    # bars: 2 cells for 1 stamina, the most cells any stamina point buys
FREE_CELLS_PER_TURN = 1  # a walk or a drop moves 1 cell for 0 stamina
MAX_GAIN_PER_TURN = 2    # a turn gives back at most 2 stamina (a rest)
# k turns cover at most FREE_CELLS_PER_TURN * k free cells, plus CELLS_PER_STAMINA cells per
# stamina point spent, with at most s + MAX_GAIN_PER_TURN * k points spent:
#   cells <= k + 2 * (s + 2k) = 5k + 2s
CELLS_PER_TURN = FREE_CELLS_PER_TURN + CELLS_PER_STAMINA * MAX_GAIN_PER_TURN  # = 5


# =============================================================================
# Distance between two cells
# =============================================================================
def manhattan(a: Pos, b: Pos) -> int:
    """Cells between a and b when only the 4 orthogonal moves exist."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def chebyshev(a: Pos, b: Pos) -> int:
    """Cells between a and b when diagonal moves also exist (a diagonal step counts as 1)."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def distance(a: Pos, b: Pos) -> int:
    """The metric d used by every heuristic. Change it here and only here.

    Jumps go in 8 directions (rules/moves.py, ALL_DIRECTIONS), so a runner can move
    diagonally: we must use Chebyshev. Manhattan would count a diagonal jump of 2 cells
    as 4 cells and over-estimate. If jumps become orthogonal only, return manhattan(a, b)."""
    return chebyshev(a, b)


def movement_stats(p: Player) -> tuple[int, int, int, int]:
    """The stats that decide where a runner can move: two runners with the same ones have the
    same one-turn moves, so h_admissible_4 builds one table for both. All four matter
    (climb: high walls, max_stamina: chains and jumps, jump_length: jumps, safe_drop: drops);
    start and current stamina do not."""
    return (p.climb, p.max_stamina, p.jump_length, p.safe_drop)


# =============================================================================
# Heuristics
# =============================================================================
class Heuristics:
    """The search heuristics of one problem.

    Each h_* method has the signature h(state) -> int used by GreedyFringe and AStarFringe,
    and returns 0 in a goal state (no checkpoint left).

    Notation: d(r, c) = distance from runner r to checkpoint c, S_r = runner r's max stamina,
    s_r = its current stamina, jump_length_r = its jump_length. Each runner has its own stats.
    """

    def __init__(self, problem: SearchProblem):
        self.checkpoints = problem.checkpoints
        # D_r: the most cells runner r can cover in one turn (see h_admissible_2).
        self.reach = [max(p.jump_length + MAX_JUMP_DROP, CELLS_PER_STAMINA * p.max_stamina)
                      for p in problem.players]

        # --- h_admissible_4 (BFS turn distance) ---------------------------------
        self.world = problem.world
        # Runners with the same movement stats move the same way, so they share one table.
        self.stats_key = [movement_stats(p) for p in problem.players]
        # One single-runner problem per stats key, with no checkpoints: its actions() and
        # result() are the real successor function, with no other runner on the map and no
        # checkpoint ever marked done.
        self.solo = {}
        for p, key in zip(problem.players, self.stats_key):
            self.solo.setdefault(key, SearchProblem(problem.world, [p], []))
        self.turn_tables = None   # stats key -> checkpoint -> {cell: min turns}; built lazily
        self.turn_ends = {}       # cache of turn_end_cells
        self.turn_table_stats = {}  # filled by precompute_turn_tables (for compare_heuristics)

    def unvisited(self, state: SearchState) -> list[Pos]:
        """The checkpoints not done yet."""
        return [cell for i, cell in enumerate(self.checkpoints) if not state.is_done(i)]

    def _max_min(self, state: SearchState, turns) -> int:
        """max over unvisited checkpoints c of min over runners r of turns(r, pstate_r, c).
        - min over runners: any runner may do c, so the best runner gives the bound for c.
        - max over checkpoints: every c must be done, so the hardest one bounds the whole cost.
        0 when no checkpoint is left (goal state)."""
        return max((min(turns(r, p, c) for r, p in enumerate(state.runners))
                    for c in self.unvisited(state)), default=0)

    # --- 1. count --------------------------------------------------------------
    def h_admissible_1(self, state: SearchState) -> int:
        """Count: the number of checkpoints not done yet.

        Admissible: a checkpoint is done only when a runner ends a turn on its cell (not
        mid-chain). A turn ends on one cell, so each turn (cost 1) completes at most one
        checkpoint, and an obstacle (cost 0) completes none: k checkpoints left need k turns.

        No +1 in mid-turn states: a runner mid-chain on the last checkpoint needs exactly one
        more turn (END_TURN), and 1 + 1 = 2 would over-estimate."""
        return len(self.unvisited(state))

    # --- 2. distance / D ------------------------------------------------------
    def _turns_by_reach(self, r: int, p: PlayerState, cell: Pos) -> int:
        """Turns runner r needs to reach `cell` if each turn covers at most D_r cells:
        ceil(d / D_r), or 1 + ceil(max(0, d - 2 * s_r) / D_r) if r is mid-turn."""
        d = distance(p.pos, cell)
        if p.mid_turn:   # only the acting runner can be mid-turn
            cells_after_chain = max(0, d - CELLS_PER_STAMINA * p.stamina)
            return 1 + math.ceil(cells_after_chain / self.reach[r])
        return math.ceil(d / self.reach[r])

    def h_admissible_2(self, state: SearchState) -> int:
        """Distance / D: max over unvisited c of min over runners r of ceil(d(r, c) / D_r),
        with D_r = max(jump_length_r + 1, 2 * S_r).
        For the acting runner mid-turn, its term is 1 + ceil(max(0, d(r, c) - 2 * s_r) / D_r).

        Admissible: D_r is the most cells runner r can cover in one turn.
          - walk or drop: 1 cell (and jump_length >= 2, so 1 < D_r);
          - jump: it lands at most 1 level lower, so it reaches at most jump_length + 1 cells;
          - obstacle chain: bars, the best obstacle, move 2 cells per stamina point, and no
            stamina comes back mid-turn, so a chain covers at most 2 * S cells.
        So runner r needs at least ceil(d(r, c) / D_r) turns to stand on c.
        Mid-turn: the rest of the chain covers at most 2 * s_r cells (s_r = stamina left), then
        END_TURN costs 1, then each turn covers at most D_r cells.

        Why the mid-turn term: obstacles cost 0, so with ceil(d / D_r) alone an obstacle onto the
        last checkpoint would take h from 1 to 0 at cost 0 (d becomes 0, but END_TURN is still
        owed). That is still admissible but not consistent. With the mid-turn term, an obstacle
        never lowers h (it moves at most 2 cells per stamina point paid), so h is consistent."""
        return self._max_min(state, self._turns_by_reach)

    # --- 3. stamina distance ----------------------------------------------------
    def _turns_by_stamina(self, r: int, p: PlayerState, cell: Pos) -> int:
        """max(0, ceil((d(r, c) - 2 * s_r) / 5)): turns runner r needs to reach `cell`."""
        cells_left = distance(p.pos, cell) - CELLS_PER_STAMINA * p.stamina
        return max(0, math.ceil(cells_left / CELLS_PER_TURN))

    def h_admissible_3(self, state: SearchState) -> int:
        """Stamina distance: max(count, max over unvisited c of min over runners r of
        max(0, ceil((d(r, c) - 2 * s_r) / 5))).

        Admissible: one turn covers at most 1 + 2 * (stamina spent) cells (walk or drop: 1 cell
        for free; bars: 2 cells per point; jumps and the other obstacles cover fewer cells per
        point). Over k turns, the stamina spent is at most s + 2k (the runner starts with s and
        gets back at most 2 per turn, with a rest). So k turns cover at most
        k + 2 * (s + 2k) = 5k + 2s cells, which gives k >= (d - 2s) / 5.
        Taking the max with the count (h_admissible_1) keeps the better of two lower bounds."""
        return max(self.h_admissible_1(state), self._max_min(state, self._turns_by_stamina))

    # --- 4. BFS turn distance -----------------------------------------------------
    # Relaxed problem. Kept: the real map (walls, pits, heights) and the real move rules
    # (walk, drop, jump, obstacle chains), with each runner's own stats; cost = 1 per turn.
    # Dropped: (1) every turn starts with FULL stamina (max_stamina); (2) the other runners
    # don't exist; (3) each checkpoint is solved on its own (order between them ignored).
    # Each dropped rule only ADDS moves (more stamina never makes a move illegal, and other
    # runners only block cells), so the relaxed problem is never harder than the real one.

    def turn_end_cells(self, r: int, pstate: PlayerState) -> frozenset[Pos]:
        """Every cell where runner r can END the turn it is in, from `pstate`, alone on the map.
        Follows obstacles (cost 0) with the real successor function until a turn-ending
        action, and collects where that action lands. Not mid-turn: walk, drop, jump, rest
        and every chain + END_TURN. Mid-turn: only the rest of the chain + END_TURN, so
        the current cell is always in the set. Cached per (stats, position, stamina, mid-turn)."""
        key = (self.stats_key[r], pstate.pos, pstate.stamina, pstate.mid_turn)
        if key not in self.turn_ends:
            solo = self.solo[self.stats_key[r]]
            start = SearchState(runners=(pstate.as_flag(),))   # only runner r on the map
            ends, seen, stack = set(), {start}, [start]
            while stack:                                      # DFS over the chain states
                state = stack.pop()
                for action in solo.actions(state):
                    child = solo.result(state, action)
                    if action.ends_turn:
                        ends.add(child.current.pos)           # the turn ends here
                    elif child not in seen:                   # obstacle: the chain goes on
                        seen.add(child)
                        stack.append(child)
            self.turn_ends[key] = frozenset(ends)
        return self.turn_ends[key]

    def precompute_turn_tables(self) -> dict:
        """Build table[stats][c][cell] = min number of turns for a runner with these stats to
        end a turn on checkpoint c, starting from `cell`, in the relaxed problem.
          1. One-turn edges: from every non-pit cell A, with full stamina and not mid-turn,
             every cell B where the runner can end a turn gives an edge A -> B (cost 1).
          2. Moves are not symmetric (a drop can't be undone), so reverse the edges.
          3. BFS from each checkpoint over the reversed edges: distance = min turns.
        Cells missing from a table cannot reach the checkpoint (math.inf).
        Done once per Heuristics object; returns (and keeps) stats for compare_heuristics."""
        start_time = time.perf_counter()
        n, m = self.world.shape
        cells = [(i, j) for i in range(n) for j in range(m) if not is_pit(self.world, (i, j))]
        tables, num_edges, visited = {}, 0, 0
        for r, key in enumerate(self.stats_key):
            if key in tables:
                continue                                   # same stats: share the table
            full = self.solo[key].players[0].max_stamina
            # Steps 1-2: reversed one-turn edges, B -> [A, ...]
            came_from = {cell: [] for cell in cells}
            for a in cells:
                for b in self.turn_end_cells(r, PlayerState(pos=a, stamina=full)):
                    came_from[b].append(a)
                    num_edges += 1
            # Step 3: one BFS per checkpoint
            tables[key] = {}
            for c in self.checkpoints:
                turns = {c: 0}
                queue = deque([c])
                while queue:
                    b = queue.popleft()
                    visited += 1
                    for a in came_from.get(b, []):         # a pit checkpoint has no edges
                        if a not in turns:
                            turns[a] = turns[b] + 1
                            queue.append(a)
                tables[key][c] = turns
        self.turn_tables = tables
        self.turn_table_stats = {
            "time_ms": (time.perf_counter() - start_time) * 1000,
            "tables": len(tables),               # one per distinct stats
            "one_turn_edges": num_edges,
            "bfs_cells_visited": visited,
        }
        return self.turn_table_stats

    def _turns_by_bfs(self, r: int, p: PlayerState, cell: Pos) -> float:
        """Turns runner r needs to end a turn on checkpoint `cell`, from the tables.
        Not mid-turn: table[cell][pos] (0 when standing on it: then it is already done).
        Mid-turn: 1 (this turn, closed by END_TURN) + the best table value over the cells
        where the current turn can end, from the actual position and stamina. Standing
        mid-chain on the checkpoint gives 1 + 0 = 1: END_TURN is still owed."""
        if self.turn_tables is None:
            self.precompute_turn_tables()                  # lazily, on first use
        table = self.turn_tables[self.stats_key[r]][cell]
        if not p.mid_turn:
            return table.get(p.pos, math.inf)
        return 1 + min(table.get(b, math.inf) for b in self.turn_end_cells(r, p))

    def h_admissible_4(self, state: SearchState) -> float:
        """BFS turn distance: max(count, max over unvisited c of min over runners r of
        turns(r, c)), with turns(r, c) read from tables computed by BFS on the real map.
        math.inf if some checkpoint cannot be reached by any runner.

        Admissible: the relaxed problem (full stamina every turn, no other runner, one
        checkpoint at a time) only adds moves, so the runner that completes c needs at least
        table[c][pos] of its own turns, and the path pays for every runner's turns.

        Consistent: on a turn-ending move A -> B of runner r, B is a one-turn neighbour of A
        in the relaxed graph, so table[A] <= 1 + table[B]. On an obstacle (cost 0), the cells
        where the turn can still end are a subset of those before, so the mid-turn term never
        drops; starting a chain gives 1 + min table[B] over one-turn neighbours B >= table[A].
        END_TURN (cost 1): the current cell is one of the ending cells, so the term drops by
        at most 1. The other runners' terms do not change."""
        return max(self.h_admissible_1(state), self._max_min(state, self._turns_by_bfs))

    # --- inadmissible: raw distance -----------------------------------------------
    def h_inadmissible(self, state: SearchState) -> int:
        """Raw distance: sum over unvisited c of min over runners r of d(r, c), in cells.

        Not admissible, for two reasons:
          - it counts cells, not turns, but one turn can cover several cells (a jump, a bars
            chain): a runner one 3-cell jump away from the last checkpoint gets h = 3, h* = 1;
          - it adds up checkpoints that may lie on the same route: on the way to the far one
            the runner passes the near one, so that stretch is counted twice.
        Counterexample on tests/configs/search_test.json: runner on (0, 0) with stamina 3,
        checkpoint (0, 5). h = 5 cells, but h* = 2 turns: a walk to (0, 1), then one chain of
        two bars (over the pits) and END_TURN."""
        return sum(min(distance(p.pos, c) for p in state.runners)
                   for c in self.unvisited(state))


# =============================================================================
# Checks
# =============================================================================
def reachable_states(problem: SearchProblem) -> list[SearchState]:
    """Every state reachable from the initial state, in breadth-first order.
    Goal states are listed but not expanded: the search stops there."""
    start = problem.initial_state()
    seen = {start}
    order = [start]
    queue = deque([start])
    while queue:
        state = queue.popleft()
        if problem.goal_test(state):
            continue
        for action in problem.actions(state):
            child = problem.result(state, action)
            if child not in seen:
                seen.add(child)
                order.append(child)
                queue.append(child)
    return order


@functools.lru_cache(maxsize=None)
def true_cost(problem: SearchProblem, state: SearchState) -> float:
    """h*(state): the optimal cost from `state` to a goal, found by our own UCS.
    math.inf if no goal can be reached from `state` (h <= inf always holds).
    Remembered per (problem, state), so checking several heuristics on the same problem
    runs UCS only once per state."""
    from_state = copy.copy(problem)             # same world, runners and checkpoints ...
    from_state.initial_state = lambda: state    # ... but the search starts at `state`
    goal, _ = graph_search(from_state, UCSFringe())
    return goal.g if goal is not None else math.inf


def check_admissible(h: Heuristic, problem: SearchProblem,
                     max_states: int | None = None, seed: int = 0
                     ) -> list[tuple[SearchState, int, float]]:
    """Every reachable state s where h over-estimates: h(s) > h*(s), with h*(s) from UCS.

    If there are more than `max_states` reachable states, a random sample of that size is
    checked instead (fixed `seed`, so the result is reproducible).
    Returns a list of (s, h(s), h*(s)); empty if no over-estimate was found."""
    states = reachable_states(problem)
    if max_states is not None and len(states) > max_states:
        states = random.Random(seed).sample(states, max_states)

    violations = []
    for state in states:
        h_star = true_cost(problem, state)
        if h(state) > h_star:
            violations.append((state, h(state), h_star))
    return violations


def check_consistent(h: Heuristic, problem: SearchProblem
                     ) -> list[tuple[SearchState, Action, SearchState, int, int, int]]:
    """Every edge s --a--> s' (s reachable and not a goal) where h(s) > c(s, a, s') + h(s').
    Returns a list of (s, a, s', c, h(s), h(s')); empty if h is consistent."""
    violations = []
    for state in reachable_states(problem):
        if problem.goal_test(state):
            continue    # the search stops at a goal: its edges are never followed
        for action in problem.actions(state):
            child = problem.result(state, action)
            cost = problem.cost(state, action, child)
            if h(state) > cost + h(child):
                violations.append((state, action, child, cost, h(state), h(child)))
    return violations
