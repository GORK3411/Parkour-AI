"""Tests for the game lens (adversarial search).

TODO: the game lens (problems/game) is not implemented yet, so every test here is skipped.
When it exists:
  - add a small hand-checked map, tests/configs/game_test.json (1 runner vs 1 chaser, few
    rounds), and load it with rules.load_config;
  - replace each skipped test below with the real check.
"""
import pytest

pytestmark = pytest.mark.skip(reason="TODO: game lens (problems/game) not implemented yet")


def test_alphabeta_returns_the_same_root_value_as_minimax():
    """Required by the brief. For several depths on game_test.json:
    alphabeta(root, depth).value == minimax(root, depth).value, and alpha-beta expands no more
    nodes than minimax."""


def test_terminal_states_and_utilities():
    """Runner on the finish (not mid-chain) -> runners win, utility +1 for MAX; every runner
    tagged -> chasers win, -1; N rounds over with a runner still free -> runners win."""


def test_tag_removes_the_runner():
    """A chaser ending a move on a runner's cell tags it: that runner is out."""


def test_expectimax_against_a_single_move_opponent():
    """With one legal chaser move, expectimax and minimax give the same value."""
