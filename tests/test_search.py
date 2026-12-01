"""Tests for the search heuristics (problems/search/heuristics.py).

Run from the repository root:  python -m pytest

Two tiny hand-made maps (tests/configs/):
  - heuristics_tiny.json           1 runner, 171 reachable states: every state is checked
  - heuristics_tiny_2runners.json  2 runners with different stats, ~6,000 reachable states:
                                   admissibility is checked on a fixed-seed random sample
"""
from pathlib import Path

import pytest

import rules
from player import PlayerState
from problems.search.fringes import AStarFringe, UCSFringe
from problems.search.heuristics import (
    Heuristics, check_admissible, check_consistent, distance, reachable_states, true_cost,
)
from problems.search.search_problem import SearchProblem, checkpoints_from_grid, graph_search
from problems.search.search_state import SearchState

CONFIGS = Path(__file__).parent / "configs"
ONE_RUNNER = "heuristics_tiny.json"
TWO_RUNNERS = "heuristics_tiny_2runners.json"
SAMPLE = 300   # most states compared with UCS per map (all of them on the 1-runner map)

ADMISSIBLE = ["h_admissible_1", "h_admissible_2", "h_admissible_3"]
ALL_HEURISTICS = ADMISSIBLE + ["h_inadmissible"]


def load_problem(name: str) -> SearchProblem:
    world, runners, _ = rules.load_config(str(CONFIGS / name))
    return SearchProblem(world, runners, checkpoints_from_grid(world))


# Module scope: one problem object per map, so true_cost's memory is shared by every test.
@pytest.fixture(scope="module", params=[ONE_RUNNER, TWO_RUNNERS])
def problem(request) -> SearchProblem:
    return load_problem(request.param)


# =============================================================================
# The distance metric
# =============================================================================
def test_diagonal_jumps_exist_so_distance_is_chebyshev():
    """Chebyshev is only right because jumps can go diagonally. If the rules ever drop
    diagonal jumps, this test fails: switch heuristics.distance to manhattan."""
    world, runners, _ = rules.load_config(str(CONFIGS / ONE_RUNNER))
    start = PlayerState(pos=(0, 2), stamina=3)
    jumps = [a.dest for a in rules.legal_actions(start, set(), runners[0], world)
             if a.kind == rules.Kind.JUMP]
    assert (2, 0) in jumps                    # 2 rows down and 2 columns left: one diagonal jump
    assert distance((0, 2), (2, 0)) == 2      # ... so it covers 2 cells, not 4


# =============================================================================
# Every heuristic is 0 at the goal
# =============================================================================
@pytest.mark.parametrize("name", ALL_HEURISTICS)
def test_heuristic_is_zero_at_every_goal(problem, name):
    h = getattr(Heuristics(problem), name)
    goals = [s for s in reachable_states(problem) if problem.goal_test(s)]
    assert goals, "the map must have a reachable goal"
    assert all(h(s) == 0 for s in goals)


# =============================================================================
# The admissible heuristics pass both checks
# =============================================================================
@pytest.mark.parametrize("name", ADMISSIBLE)
def test_admissible(problem, name):
    h = getattr(Heuristics(problem), name)
    assert check_admissible(h, problem, max_states=SAMPLE) == []


@pytest.mark.parametrize("name", ADMISSIBLE)
def test_consistent(problem, name):
    h = getattr(Heuristics(problem), name)
    assert check_consistent(h, problem) == []


@pytest.mark.parametrize("name", ADMISSIBLE)
def test_astar_finds_the_ucs_cost(problem, name):
    """A consistent heuristic keeps A* (graph search, closed set) optimal."""
    ucs_goal, _ = graph_search(problem, UCSFringe())
    astar_goal, _ = graph_search(problem, AStarFringe(getattr(Heuristics(problem), name)))
    assert astar_goal.g == ucs_goal.g


# =============================================================================
# The inadmissible heuristic really over-estimates
# =============================================================================
def test_inadmissible_counterexample():
    """Runner on (0, 2) with stamina 3, only checkpoint (3, 0) left (checkpoint 0, (0, 3), done).
    h = 3 cells, but 2 turns are enough: a diagonal jump to (2, 0), then a walk to (3, 0)."""
    problem = load_problem(ONE_RUNNER)
    assert problem.checkpoints == [(0, 3), (3, 0)]
    state = SearchState(runners=(PlayerState(pos=(0, 2), stamina=3),), done=0b01)
    assert Heuristics(problem).h_inadmissible(state) == 3
    assert true_cost(problem, state) == 2


def test_check_admissible_finds_the_inadmissible_heuristic():
    problem = load_problem(ONE_RUNNER)
    assert check_admissible(Heuristics(problem).h_inadmissible, problem) != []
