"""Search heuristics, and the code that checks them (admissibility, consistency).

Path cost = number of turns taken by all runners: a turn-ending action (walk, jump, drop,
rest, END_TURN) costs 1, an obstacle costs 0. A heuristic h(state) estimates how many turns
are still needed before every checkpoint is done. Each one is a relaxation: it ignores
heights, walls, pits and the other runners, and keeps only how far a runner can get per turn.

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
from collections import deque

from player import PlayerState, Pos
from problems.search.fringes import Heuristic, UCSFringe
from problems.search.search_problem import SearchProblem, graph_search
from problems.search.search_state import SearchState
from rules import Action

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

    # --- inadmissible: raw distance -----------------------------------------------
    def h_inadmissible(self, state: SearchState) -> int:
        """Raw distance: sum over unvisited c of min over runners r of d(r, c), in cells.

        Not admissible, for two reasons:
          - it counts cells, not turns, but one turn can cover several cells (a jump, a bars
            chain): a runner one 3-cell jump away from the last checkpoint gets h = 3, h* = 1;
          - it adds up checkpoints that may lie on the same route: on the way to the far one
            the runner passes the near one, so that stretch is counted twice.
        Counterexample on tests/configs/heuristics_tiny.json: runner on (0, 2) with stamina 3,
        only checkpoint (3, 0) left. h = 3 cells, but h* = 2 turns: a diagonal jump over the
        pit to (2, 0), then a walk to (3, 0)."""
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
