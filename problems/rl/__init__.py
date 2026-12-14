"""RL lens (bonus): the MDP hidden behind reset() / step(), tabular Q-learning, and the exact
grading of the learned policy against value iteration's."""
from problems.rl.env import ParkourEnv, load_env, load_rl_settings
from problems.rl.evaluate import (
    NotConverged, agreement, check_settings, evaluate_exactly, optimal_policy, regret, regret_bound,
)
from problems.rl.q_learning import (
    STEP_SIZES, QResult, best_action, epsilon_at, epsilon_greedy, greedy_policy, q_learning, q_of,
    train, values,
)

__all__ = [
    "ParkourEnv", "load_env", "load_rl_settings",
    "NotConverged", "agreement", "check_settings", "evaluate_exactly", "optimal_policy", "regret",
    "regret_bound",
    "STEP_SIZES", "QResult", "train", "best_action", "epsilon_at", "epsilon_greedy", "greedy_policy", "q_learning", "q_of",
    "values",
]
