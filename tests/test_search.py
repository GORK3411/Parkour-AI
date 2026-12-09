"""Tests for the search lens: graph search (DFS, BFS, UCS, greedy, A*) and the heuristics.

Only map: tests/configs/search_test.json (3 x 6, 1 runner, 1 checkpoint G at (1,5)).

    heights   c0 c1 c2 c3 c4 c5          bars:      (0,1)-(0,2), (0,3)-(0,4), (1,0)-(1,1)
       r0      1  1  .  1  .  1          low walls: every edge of row 2,
       r1      S  1  1  2  .  G                     (1,0)-(2,0) and (1,5)-(2,5)
       r2      1  1  1  1  1  1          . = pit;  S = start (1,0), 3 stamina (max 3)

Optimal cost = 3 turns, by hand:
  turn 1: bars to (1,2) (1 stamina), high wall up to (1,3) (2 stamina), END_TURN -> 0 + 1 = 1;
  turn 2: rest -> 1 + 2 = 3;
  turn 3: jump (1,3) -> (1,5), 2 cells from height 2 down to 1: 2 * 2 - 1 = 3 stamina.
It cannot be 2: after the chain to (1,3) at most 1 stamina is left, too little for the jump,
and the one-chain route through row 2 needs 7 low walls (7 stamina).
How the optimal cost changes with stamina is tested in its own section (stamina sweep).

More problems are built in code from the same map (no other config file):
  - the same runner with another stamina, for the stamina sweep;
  - a 2-runner problem (the second runner has other stats), for the heuristics;
  - problems with other checkpoint lists, for the edge cases (start on the goal, unreachable goal).

Run from the repository root:  python -m pytest tests/test_search.py
"""
import math
from dataclasses import replace
from pathlib import Path

import pytest

import rules
from player import PlayerState
from problems.search.fringes import (
    AStarFringe, GreedyFringe, QueueFringe, StackFringe, UCSFringe,
)
from problems.search.heuristics import (
    Heuristics, check_admissible, check_consistent, reachable_states, true_cost,
)
from problems.search.search_problem import SearchProblem, checkpoints_from_grid, graph_search
from problems.search.search_state import SearchState

CONFIG = Path(__file__).parent / "configs" / "search_test.json"
OPTIMAL_COST = 3
SAMPLE = 300   # most states compared with UCS in check_admissible (fixed seed inside)

ADMISSIBLE = ["h_admissible_1", "h_admissible_2", "h_admissible_4"]
ALL_HEURISTICS = ADMISSIBLE + ["h_inadmissible"]

WORLD, RUNNERS, _ = rules.load_config(str(CONFIG))


def make_problem(checkpoints=None, runners=None) -> SearchProblem:
    """The test problem; by default the map's own runner and checkpoints (the -1 cells)."""
    return SearchProblem(WORLD, runners or RUNNERS,
                         checkpoints if checkpoints is not None else checkpoints_from_grid(WORLD))


def with_stamina(stamina: int) -> SearchProblem:
    """The test problem with the runner's stamina AND max stamina both set to `stamina`
    (stamina can never be above max_stamina)."""
    return make_problem(runners=[replace(RUNNERS[0], stamina=stamina, max_stamina=stamina)])


def two_runner_problem() -> SearchProblem:
    """Same map, plus a second runner on (0,0) with less stamina (max 1), so that the
    heuristics' per-runner bounds (min over runners, D_r per runner) are exercised."""
    second = replace(RUNNERS[0], start=(0, 0), stamina=1, max_stamina=1)
    return make_problem(runners=RUNNERS + [second])


def exhaustive_cost(problem: SearchProblem) -> float:
    """Independent check of the optimal cost (not graph_search): Bellman-Ford over every
    reachable state. cost[s] = 0 at a goal, else min over edges of c(s, a, s') + cost[s'],
    repeated until nothing changes. Fine for a few hundred states."""
    states = reachable_states(problem)
    cost = {s: 0 if problem.goal_test(s) else math.inf for s in states}
    changed = True
    while changed:
        changed = False
        for s in states:
            if problem.goal_test(s):
                continue
            for a in problem.actions(s):
                child = problem.result(s, a)
                new = problem.cost(s, a, child) + cost[child]
                if new < cost[s]:
                    cost[s], changed = new, True
    return cost[problem.initial_state()]


def fringes(problem: SearchProblem) -> dict:
    """A fresh fringe for every strategy (a fringe keeps the nodes pushed into it)."""
    hs = Heuristics(problem)
    out = {"dfs": StackFringe(), "bfs": QueueFringe(), "ucs": UCSFringe()}
    for name in ALL_HEURISTICS:
        out[f"greedy {name}"] = GreedyFringe(getattr(hs, name))
        out[f"astar {name}"] = AStarFringe(getattr(hs, name))
    return out


# =============================================================================
# Optimal cost (required by the brief)
# =============================================================================
def test_the_map_has_one_checkpoint():
    assert make_problem().checkpoints == [(1, 5)]


def test_exhaustive_solver_finds_the_hand_computed_cost():
    assert exhaustive_cost(make_problem()) == OPTIMAL_COST


def test_ucs_returns_the_optimal_cost():
    goal, _ = graph_search(make_problem(), UCSFringe())
    assert goal.g == OPTIMAL_COST


@pytest.mark.parametrize("name", ADMISSIBLE)
def test_astar_returns_the_optimal_cost(name):
    problem = make_problem()
    goal, _ = graph_search(problem, AStarFringe(getattr(Heuristics(problem), name)))
    assert goal.g == OPTIMAL_COST


@pytest.mark.parametrize("name", ADMISSIBLE)
def test_astar_matches_ucs_with_two_runners(name):
    problem = two_runner_problem()
    ucs_goal, _ = graph_search(problem, UCSFringe())
    astar_goal, _ = graph_search(problem, AStarFringe(getattr(Heuristics(problem), name)))
    assert astar_goal.g == ucs_goal.g == exhaustive_cost(problem)


def test_every_strategy_reaches_the_goal_and_never_beats_the_optimum():
    """DFS, BFS and greedy need not be optimal, but they must find a real goal."""
    problem = make_problem()
    for name, fringe in fringes(problem).items():
        goal, _ = graph_search(problem, fringe)
        assert goal is not None and problem.goal_test(goal.state), name
        assert goal.g >= OPTIMAL_COST, name


def test_path_cost_counts_turns():
    """g = number of turn-ending actions on the path (obstacles are free)."""
    goal, _ = graph_search(make_problem(), UCSFringe())
    assert goal.g == sum(1 for a in goal.path() if a.ends_turn)


# =============================================================================
# Stamina sweep: same map and start, stamina = max stamina = s
# =============================================================================
# (stamina, optimal cost), worked out by hand:
#   4 -> 3: the same plan as with 3 stamina. The chain to (1,3) costs 3, so 1 + 1 = 2
#           is left after END_TURN: too little for the jump (3), so a rest is needed.
#   6 -> 2: the chain to (1,3) leaves 3 + 1 = 4 stamina, enough to jump to (1,5) on turn 2.
#           It cannot be 1: the only one-turn route is the 7 low walls below.
#   10 -> 1: one chain of 7 low walls: down to (2,0), along row 2 to (2,5), up to (1,5),
#           then END_TURN. 7 stamina <= 10.
STAMINA_COSTS = [(4, 3), (6, 2), (10, 1)]


@pytest.mark.parametrize("stamina, cost", STAMINA_COSTS)
def test_exhaustive_cost_by_stamina(stamina, cost):
    """The independent solver confirms the hand-computed costs."""
    assert exhaustive_cost(with_stamina(stamina)) == cost


@pytest.mark.parametrize("stamina, cost", STAMINA_COSTS)
def test_ucs_cost_by_stamina(stamina, cost):
    goal, _ = graph_search(with_stamina(stamina), UCSFringe())
    assert goal.g == cost


@pytest.mark.parametrize("name", ADMISSIBLE)
@pytest.mark.parametrize("stamina, cost", STAMINA_COSTS)
def test_astar_cost_by_stamina(stamina, cost, name):
    problem = with_stamina(stamina)
    goal, _ = graph_search(problem, AStarFringe(getattr(Heuristics(problem), name)))
    assert goal.g == cost


# =============================================================================
# Edge cases
# =============================================================================
def test_start_already_on_the_goal():
    """The checkpoint is the start cell: the initial state is a goal, found at cost 0 with
    nothing expanded (goal test on removal: the root is popped and tested first)."""
    problem = make_problem(checkpoints=[RUNNERS[0].start])
    assert problem.goal_test(problem.initial_state())
    for name, fringe in fringes(problem).items():
        goal, expanded = graph_search(problem, fringe)
        assert (goal.g, expanded) == (0, 0), name


def test_unreachable_goal():
    """The checkpoint is a pit, where no runner can ever stand: every strategy returns None
    after expanding every reachable state."""
    problem = make_problem(checkpoints=[(0, 2)])
    for name, fringe in fringes(problem).items():
        goal, expanded = graph_search(problem, fringe)
        assert goal is None, name
        assert expanded == len(reachable_states(problem)), name
    assert true_cost(problem, problem.initial_state()) == math.inf


# =============================================================================
# Heuristics: values worked out by hand
# =============================================================================
def test_heuristic_values_at_the_start():
    """Runner on (1,0), 3 stamina (max 3), checkpoint (1,5), d = 5 (Chebyshev).
    h1 = 1 checkpoint left.
    h2 = ceil(5 / D) with D = max(jump_length + 1, 2 * max_stamina) = max(3, 6) = 6  -> 1.
    h_inadmissible = 5 cells."""
    problem = make_problem()
    hs, start = Heuristics(problem), problem.initial_state()
    assert [hs.h_admissible_1(start), hs.h_admissible_2(start),
            hs.h_inadmissible(start)] == [1, 1, 5]


def test_heuristic_values_mid_chain():
    """Mid-chain on (1,2) after the bars, 2 stamina left: high wall to (1,3) + END_TURN,
    rest, jump = 3 turns left (h* = 3), as from the start.
    h2 mid-turn term = 1 + ceil(max(0, 3 - 2 * 2) / 6) = 1 (d = 3 from (1,2))."""
    problem = make_problem()
    hs = Heuristics(problem)
    state = SearchState(runners=(PlayerState((1, 2), 2, chain=1),))
    assert true_cost(problem, state) == 3
    assert [hs.h_admissible_1(state), hs.h_admissible_2(state)] == [1, 1]


def test_bfs_turn_distance_values():
    """h_admissible_4 uses the real map but starts every turn with FULL stamina (3).
    Start (1,0): turn 1 can end on (1,3) (bars + high wall, 3 stamina); from (1,3) with full
    stamina the jump to (1,5) (3 stamina) is turn 2. So h4 = 2, below h* = 3: the relaxation
    skips the rest the real runner needs (only 1 stamina left after the chain).
    Mid-chain on (1,2) with 2 stamina: the turn can end on (1,2) or, after the high wall,
    on (1,3): 1 + min(table[(1,2)] = 2, table[(1,3)] = 1) = 2.
    Mid-chain on the checkpoint itself: END_TURN is still owed, so 1 (not 0)."""
    problem = make_problem()
    hs = Heuristics(problem)
    start = problem.initial_state()
    after_bars = SearchState(runners=(PlayerState((1, 2), 2, chain=1),))
    on_goal_mid_chain = SearchState(runners=(PlayerState((1, 5), 0, chain=1),))
    assert hs.h_admissible_4(start) == 2
    assert true_cost(problem, start) == OPTIMAL_COST
    assert hs.turn_end_cells(0, after_bars.current) == {(1, 2), (1, 3)}
    assert hs.h_admissible_4(after_bars) == 2
    assert hs.h_admissible_4(on_goal_mid_chain) == 1


# =============================================================================
# Heuristics: admissibility and consistency checked by code
# =============================================================================
@pytest.fixture(scope="module", params=["1 runner", "2 runners"])
def problem(request) -> SearchProblem:
    """Module scope: one problem object per variant, so true_cost's memory is shared."""
    return make_problem() if request.param == "1 runner" else two_runner_problem()


@pytest.mark.parametrize("name", ALL_HEURISTICS)
def test_heuristic_is_zero_at_every_goal(problem, name):
    h = getattr(Heuristics(problem), name)
    goals = [s for s in reachable_states(problem) if problem.goal_test(s)]
    assert goals, "the map must have a reachable goal"
    assert all(h(s) == 0 for s in goals)


@pytest.mark.parametrize("name", ADMISSIBLE)
def test_admissible(problem, name):
    h = getattr(Heuristics(problem), name)
    assert check_admissible(h, problem, max_states=SAMPLE) == []


@pytest.mark.parametrize("name", ADMISSIBLE)
def test_consistent(problem, name):
    h = getattr(Heuristics(problem), name)
    assert check_consistent(h, problem) == []


def test_bfs_turn_distance_dominates_the_count(problem):
    """h_admissible_4 = max(h_admissible_1, table part), so it is never below the count."""
    hs = Heuristics(problem)
    assert all(hs.h_admissible_4(s) >= hs.h_admissible_1(s) for s in reachable_states(problem))


def test_bfs_turn_distance_shares_tables_between_identical_runners():
    """Two runners with the same movement stats share one table; the 2-runner problem's
    second runner has another max_stamina, so it gets its own."""
    same = make_problem(runners=RUNNERS + [replace(RUNNERS[0], start=(0, 0))])
    assert Heuristics(same).precompute_turn_tables()["tables"] == 1
    assert Heuristics(two_runner_problem()).precompute_turn_tables()["tables"] == 2


def test_inadmissible_counterexample():
    """The start state: h_inadmissible counts 5 cells, but 3 turns are enough
    (one chain covers 3 cells, then a 2-cell jump). With 10 stamina it is even 1 turn."""
    problem = make_problem()
    start = problem.initial_state()
    assert Heuristics(problem).h_inadmissible(start) == 5
    assert true_cost(problem, start) == OPTIMAL_COST


def test_check_admissible_catches_the_inadmissible_heuristic():
    problem = make_problem()
    violations = check_admissible(Heuristics(problem).h_inadmissible, problem)
    assert problem.initial_state() in [s for s, _, _ in violations]


def test_check_consistent_catches_the_inadmissible_heuristic():
    problem = make_problem()
    assert check_consistent(Heuristics(problem).h_inadmissible, problem) != []
