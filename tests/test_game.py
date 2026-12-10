import pytest
import rules
from problems.game.game_problem import GameProblem
from problems.game.game_state import GameState
from problems.game.adversarial import minimax, alpha_beta

def test_minimax_vs_alphabeta():
    """Alpha-beta MUST return the same root value as minimax."""
    # Load a small instance
    world, runners, chasers = rules.load_config("config.json")
    problem = GameProblem(world, runners, chasers, max_rounds=5)
    state = problem.initial_state()
    
    depth = 2
    val_minimax, _ = minimax(problem, state, depth)
    val_ab, _ = alpha_beta(problem, state, depth, float('-inf'), float('inf'))
    
    assert val_minimax == val_ab, f"Minimax ({val_minimax}) and Alpha-Beta ({val_ab}) must agree on the root value."

if __name__ == "__main__":
    test_minimax_vs_alphabeta()
    print("Test passed: Minimax and Alpha-Beta agree on the root value.")
