"""Tests for the RL lens (bonus).

TODO: the RL lens (environment + Q-learning) is not implemented yet, so every test here is skipped.
"""
import pytest

pytestmark = pytest.mark.skip(reason="TODO: RL lens not implemented yet")


def test_reset_returns_the_start_state():
    """env.reset() returns the runner's start state from the config."""


def test_step_samples_from_the_mdp_transitions():
    """With a fixed seed, the frequencies of env.step(a) outcomes match mdp.transitions(s, a)."""


def test_q_learning_is_reproducible_with_a_seed():
    """Two q_learning runs with the same seed give the same Q-table."""


def test_q_learning_policy_matches_value_iteration_on_a_tiny_map():
    """After enough episodes on a tiny deterministic map, the greedy policy equals the VI policy."""
