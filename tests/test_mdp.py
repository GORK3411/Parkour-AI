"""Tests for the MDP lens.

TODO: the MDP lens (problems/mdp) is not implemented yet, so every test here is skipped.
When it exists:
  - add a small hand-checked map, tests/configs/mdp_test.json, and load it with rules.load_config;
  - replace each skipped test below with the real check.
"""
import pytest

pytestmark = pytest.mark.skip(reason="TODO: MDP lens (problems/mdp) not implemented yet")


def test_value_iteration_and_policy_iteration_agree():
    """Required by the brief. On mdp_test.json: the same policy in every state (or equal
    Q-values where actions tie), and |V_vi(s) - V_pi(s)| < tolerance for every state."""


def test_transition_probabilities_sum_to_one():
    """For every state s and legal action a: sum of p over mdp.transitions(s, a) == 1."""


def test_deterministic_world_matches_rules_apply():
    """With every failure probability at 0, transitions(s, a) == [(1.0, rules.apply(...))]."""


def test_goal_and_death_are_absorbing():
    """No action leaves the goal (chain counter 0) or a dead state."""


def test_value_iteration_on_a_hand_solved_map():
    """A 1 x 3 corridor with a known optimal value at the start (worked out by hand)."""
