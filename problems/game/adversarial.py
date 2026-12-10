"""Adversarial search algorithms: Minimax, Alpha-Beta, and Expectimax."""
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
