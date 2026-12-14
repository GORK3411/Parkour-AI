"""Game-lens tests on a tiny, hand-checked map (tests/configs/game_test.json, 3 x 3).

Hand facts for game_test.json:
  - flat ground, one goal at (0,0);
  - the runner starts at (0,1), i.e. ONE walk from the goal, and runners move first,
    so the runner ends its first turn on the goal and wins. Root value +1000;
    the only winning first move is WALK to (0,0);
  - the chaser starts at (2,2), Chebyshev distance 4 away, too far to matter.

Second hand-checked case, built in code (1 x 2, no goal): the runner at (0,0) is boxed
next to the chaser at (0,1). The runner can only rest, then the chaser walks onto the
runner's cell and tags it. Result: runner out, utility -1000, and the game is terminal.
"""
from pathlib import Path
from dataclasses import replace

import numpy as np
import rules
from player import Player
from problems.game.game_problem import GameProblem
from problems.game.adversarial import (
    Stats, alpha_beta, expectimax, expectimax_alpha_beta, minimax,
)

CONFIG = Path(__file__).parent / "configs" / "game_test.json"
WORLD, RUNNERS, CHASERS = rules.load_config(str(CONFIG))

# The game_test.json map is small enough to solve by hand; a couple of rounds are plenty.
MAX_ROUNDS = 5
FINISH = 1000.0
CAUGHT = 1000.0


def _problem() -> GameProblem:
    return GameProblem(WORLD, RUNNERS, CHASERS, max_rounds=MAX_ROUNDS)


# =============================================================================
# The hand-checked outcome of game_test.json
# =============================================================================
def test_runner_wins_in_one_turn():
    """Depth 1 is enough: the runner walks onto the goal at (0,0), value +1000."""
    problem = _problem()
    state = problem.initial_state()
    val, action = alpha_beta(problem, state, 1, float("-inf"), float("inf"))

    assert val == FINISH, "the runner reaches the goal, so the value is +1000"
    assert action == rules.Action(rules.Kind.WALK, (0, 0)), "the winning move is WALK to the goal"
    assert problem.terminal_test(problem.result(state, action))


def test_minimax_and_alpha_beta_agree_on_this_map():
    """Alpha-beta is exact: same root value as minimax, at the same node cost or less."""
    problem = _problem()
    state = problem.initial_state()
    for depth in (1, 2, 3):
        mm_stats, ab_stats = Stats(), Stats()
        val_mm, _ = minimax(problem, state, depth, mm_stats)
        val_ab, _ = alpha_beta(problem, state, depth, float("-inf"), float("inf"), ab_stats)
        assert val_mm == val_ab == FINISH
        assert ab_stats.nodes <= mm_stats.nodes


def test_expectimax_alpha_beta_matches_expectimax():
    """Pruning the chance nodes must not change the runner's value or chosen action."""
    problem = _problem()
    state = problem.initial_state()
    for depth in (2, 3):
        full_stats, bound_stats = Stats(), Stats()
        val_full, action_full = expectimax(problem, state, depth, full_stats)
        val_bounds, action_bounds = expectimax_alpha_beta(
            problem, state, depth, float("-inf"), float("inf"), bound_stats)
        assert val_full == val_bounds == FINISH
        assert action_full == action_bounds
        assert bound_stats.nodes <= full_stats.nodes


# =============================================================================
# Terminal test and utility, read straight off the hand-checked map
# =============================================================================
def test_finished_runner_is_terminal_and_scores_plus_finish():
    problem = _problem()
    state = problem.initial_state().mark_finished(0)
    assert problem.terminal_test(state)
    assert problem.utility(state) == FINISH


def test_caught_runner_is_terminal_and_scores_minus_caught():
    problem = _problem()
    state = problem.initial_state().mark_eliminated(0)
    assert problem.terminal_test(state)
    assert problem.utility(state) == -CAUGHT


def test_rounds_running_out_is_terminal():
    problem = _problem()
    state = problem.initial_state()
    assert state.rounds_left == MAX_ROUNDS
    assert not problem.terminal_test(state)
    assert problem.terminal_test(replace(state, rounds_left=0))


# =============================================================================
# A tag, on the 1 x 2 boxed map built in code (hand-checked)
# =============================================================================
def _boxed_problem() -> GameProblem:
    """1 x 2 flat corridor, no goal. Runner at (0,0), chaser at (0,1): the chaser is
    one step away and the runner has nowhere to go."""
    world = rules.World(
        grid=np.array([[1.0, 1.0]]),
        heights=np.array([[1, 1]]),
        h_edges=np.array([[0]]),          # 1 x (m-1) = 1 x 1
        v_edges=np.zeros((0, 2), int),    # (n-1) x m = 0 x 2
        probs={},
    )
    stats = dict(stamina=5, climb=2, max_stamina=5, jump_length=2, safe_drop=2)
    runner = Player(start=(0, 0), **stats)
    chaser = Player(start=(0, 1), **stats)
    return GameProblem(world, [runner], [chaser], max_rounds=MAX_ROUNDS)


def test_chaser_tags_a_boxed_runner():
    problem = _boxed_problem()
    state = problem.initial_state()
    assert state.is_runner_acting

    # The runner is blocked: its only legal move is to rest.
    assert problem.actions(state) == [rules.Action(rules.Kind.REST)]
    state = problem.result(state, rules.Action(rules.Kind.REST))
    assert state.is_chaser_acting

    # The chaser walks onto the runner's cell and tags it.
    state = problem.result(state, rules.Action(rules.Kind.WALK, (0, 0)))

    assert state.is_eliminated(0)
    assert problem.terminal_test(state)
    assert problem.utility(state) == -CAUGHT


def test_score_bounds_cover_every_score_in_the_tree():
    """Every state reachable from the start scores inside the root bounds
    (the invariant expectimax_alpha_beta relies on)."""
    problem = _problem()
    root = problem.initial_state()
    states = _states_within(problem, root, 2)
    root_low, root_high = problem.score_bounds(root)

    for state in states:
        low, high = problem.score_bounds(state)
        assert low <= high
        score = problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state)
        assert low <= score <= high
        assert root_low <= score <= root_high


def _states_within(problem, state, depth):
    """Every state the search tree can reach, including the root."""
    found = [state]
    if depth == 0 or problem.terminal_test(state):
        return found
    for action in problem.actions(state):
        found.extend(_states_within(problem, problem.result(state, action), depth - 1))
    return found


if __name__ == "__main__":
    test_runner_wins_in_one_turn()
    test_minimax_and_alpha_beta_agree_on_this_map()
    test_expectimax_alpha_beta_matches_expectimax()
    test_finished_runner_is_terminal_and_scores_plus_finish()
    test_caught_runner_is_terminal_and_scores_minus_caught()
    test_rounds_running_out_is_terminal()
    test_chaser_tags_a_boxed_runner()
    test_score_bounds_cover_every_score_in_the_tree()
    print("All game tests passed.")
