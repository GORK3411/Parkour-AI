"""Adversarial search algorithms: Minimax, Alpha-Beta, Expectimax, and Expectimax with bounds."""
from __future__ import annotations

import random
from typing import Callable
from problems.game.game_problem import GameProblem
from problems.game.game_state import GameState
from rules.actions import Action

# Type for the evaluation function: GameState -> float
Heuristic = Callable[[GameState], float]


class Stats:
    """Wrapper to count nodes expanded during search."""
    def __init__(self):
        self.nodes = 0

    def expanded(self):
        self.nodes += 1


def minimax(problem: GameProblem, state: GameState, depth: int, stats: Stats | None = None) -> tuple[float, Action | None]:
    """Minimax: MAX (runners) wants to maximize, MIN (chasers) wants to minimize."""
    if stats: stats.expanded()
    
    if depth == 0 or problem.terminal_test(state):
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    actions = problem.actions(state)
    if not actions:
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    if state.is_runner_acting:
        # MAX (Runners)
        best_val = float('-inf')
        best_action = None
        for action in actions:
            val, _ = minimax(problem, problem.result(state, action), depth - 1, stats)
            if val > best_val:
                best_val, best_action = val, action
        return best_val, best_action
    else:
        # MIN (Chasers)
        best_val = float('inf')
        best_action = None
        for action in actions:
            val, _ = minimax(problem, problem.result(state, action), depth - 1, stats)
            if val < best_val:
                best_val, best_action = val, action
        return best_val, best_action


def alpha_beta(problem: GameProblem, state: GameState, depth: int, alpha: float, beta: float, stats: Stats | None = None) -> tuple[float, Action | None]:
    """Alpha-Beta pruning: same results as Minimax but faster."""
    if stats: stats.expanded()

    if depth == 0 or problem.terminal_test(state):
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    actions = problem.actions(state)
    if not actions:
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    if state.is_runner_acting:
        # MAX (Runners)
        best_val = float('-inf')
        best_action = None
        for action in actions:
            val, _ = alpha_beta(problem, problem.result(state, action), depth - 1, alpha, beta, stats)
            if val > best_val:
                best_val, best_action = val, action
            alpha = max(alpha, best_val)
            if beta <= alpha:
                break # Beta cut-off
        return best_val, best_action
    else:
        # MIN (Chasers)
        best_val = float('inf')
        best_action = None
        for action in actions:
            val, _ = alpha_beta(problem, problem.result(state, action), depth - 1, alpha, beta, stats)
            if val < best_val:
                best_val, best_action = val, action
            beta = min(beta, best_val)
            if beta <= alpha:
                break # Alpha cut-off
        return best_val, best_action


def expectimax(problem: GameProblem, state: GameState, depth: int, stats: Stats | None = None) -> tuple[float, Action | None]:
    """Expectimax: MAX (runners) optimizes for the expected value of MIN (chasers)."""
    if stats: stats.expanded()

    if depth == 0 or problem.terminal_test(state):
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    actions = problem.actions(state)
    if not actions:
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    if state.is_runner_acting:
        # MAX (Runners) - still tries to maximize
        best_val = float('-inf')
        best_action = None
        for action in actions:
            val, _ = expectimax(problem, problem.result(state, action), depth - 1, stats)
            if val > best_val:
                best_val, best_action = val, action
        return best_val, best_action
    else:
        # CHANCE (Chasers) - average of all possible actions (assuming random chaser)
        total_val = 0.0
        for action in actions:
            val, _ = expectimax(problem, problem.result(state, action), depth - 1, stats)
            total_val += val
        return total_val / len(actions), random.choice(actions)


def expectimax_alpha_beta(problem: GameProblem, state: GameState, depth: int,
                           alpha: float, beta: float, stats: Stats | None = None) -> tuple[float, Action | None]:
    """Expectimax, cutting a chance node when its average cannot enter (alpha, beta).

    Called with alpha=-inf and beta=+inf, the runner's value and action match expectimax.
    The first runner move is scored exactly. Later moves are dropped when even the
    highest score still possible from that state cannot beat the best move so far.
    """
    if stats:
        stats.expanded()

    if depth == 0 or problem.terminal_test(state):
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    actions = problem.actions(state)
    if not actions:
        return problem.utility(state) if problem.terminal_test(state) else problem.evaluation(state), None

    if state.is_runner_acting:
        best_val = float("-inf")
        best_action = None
        # -inf on the first child, then the best exact value. A cutoff from a
        # chance node is only an upper bound, and only when it is <= this window,
        # so it can never replace the best exact move.
        window = float("-inf")
        for action in actions:
            val, _ = expectimax_alpha_beta(problem, problem.result(state, action), depth - 1, window, beta, stats)
            if val > best_val:
                best_val, best_action = val, action
                window = best_val
            if beta <= window:
                break
        return best_val, best_action

    # Chance node. Children are searched with a wide window so the average stays
    # exact; the bounds are what let us skip the tail.
    successors = [(action, problem.result(state, action)) for action in actions]
    bounds = [problem.score_bounds(succ) for _, succ in successors]
    n = len(successors)
    total = 0.0
    for i, (_, succ) in enumerate(successors):
        rest_high = sum(bounds[j][1] for j in range(i, n))
        rest_low = sum(bounds[j][0] for j in range(i, n))
        upper = (total + rest_high) / n
        lower = (total + rest_low) / n
        if upper <= alpha:
            return upper, None
        if lower >= beta:
            return lower, None
        val, _ = expectimax_alpha_beta(problem, succ, depth - 1, float("-inf"), float("inf"), stats)
        total += val
    return total / n, random.choice(actions)
