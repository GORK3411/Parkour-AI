"""Tests for the shared rules package (rules/): legal actions, stamina costs, apply, end_turn,
at_goal, and the world helpers.

Every expected answer is worked out by hand on tests/configs/rules_test.json (5 x 5, 1 runner,
climb 2, max_stamina 5, jump_length 2, safe_drop 2):

    heights          c0 c1 c2 c3 c4        features
              r0      3  3  3  3  5        (0,0) goal; low wall (0,3)-(0,4); (0,4) tower, 2 higher
              r1      3  3  3  3  2        low wall (1,0)-(1,1); (1,4) 1 lower
              r2      3  3  .  3  3        (2,2) pit; bars (2,1)-(2,2); (2,4) slippery p = 0.5
              r3      3  3  3  3  3
              r4      1  3  6  3  0        (4,0) 2 lower; (4,2) 3 higher; (4,4) 3 lower

Run from the repository root:  python -m pytest tests/test_rules.py
"""
from dataclasses import replace
from pathlib import Path

import pytest

import rules
from player import Player, PlayerState
from problems.search.heuristics import distance
from rules import Action, Kind

CONFIG = Path(__file__).parent / "configs" / "rules_test.json"
WORLD, RUNNERS, _ = rules.load_config(str(CONFIG))
STATS = RUNNERS[0]


def legal(pos, stamina=5, chain=0, occupied=frozenset(), stats=STATS) -> set[tuple[str, tuple | None]]:
    """The legal actions at `pos` as a set of (kind name, dest), easy to compare with a hand list."""
    pstate = PlayerState(pos, stamina, chain)
    return {(a.kind.name, a.dest) for a in rules.legal_actions(pstate, set(occupied), stats, WORLD)}


def cost(pos, kind, dest=None) -> int:
    return rules.stamina_cost(PlayerState(pos, 5), Action(kind, dest), STATS, WORLD)


# =============================================================================
# Config and world helpers
# =============================================================================
def test_load_config_reads_the_map_and_the_runner():
    assert WORLD.shape == (5, 5)
    assert STATS == Player(climb=2, max_stamina=5, jump_length=2, safe_drop=2, start=(1, 1), stamina=5)


def test_cell_helpers():
    assert rules.is_goal_cell(WORLD, (0, 0))
    assert rules.is_pit(WORLD, (2, 2))
    assert rules.is_slippery(WORLD, (2, 4)) and rules.slip_success_prob(WORLD, (2, 4)) == 0.5
    assert not rules.is_slippery(WORLD, (1, 1)) and rules.slip_success_prob(WORLD, (1, 1)) == 1.0
    assert rules.height(WORLD, (0, 4)) == 5


def test_edge_lookup_works_in_both_directions():
    assert rules.edge(WORLD, (1, 0), (1, 1)) == rules.edge(WORLD, (1, 1), (1, 0)) == 1   # low wall
    assert rules.edge(WORLD, (2, 1), (2, 2)) == 2                                         # bars
    assert rules.edge(WORLD, (0, 0), (1, 0)) == 0                                         # nothing
    with pytest.raises(ValueError):
        rules.edge(WORLD, (0, 0), (1, 1))          # diagonal cells share no edge


def test_high_walls_come_from_heights():
    assert rules.has_high_wall(WORLD, (0, 3), (0, 4))
    assert not rules.has_high_wall(WORLD, (0, 0), (0, 1))


def test_player_rejects_a_short_jump_length():
    with pytest.raises(ValueError):
        replace(STATS, jump_length=1)


# =============================================================================
# Stamina costs
# =============================================================================
def test_fixed_costs():
    assert cost((1, 1), Kind.WALK, (0, 1)) == 0
    assert cost((3, 0), Kind.DROP, (4, 0)) == 0
    assert cost((1, 1), Kind.REST) == 0
    assert cost((1, 1), Kind.END_TURN) == 0
    assert cost((1, 1), Kind.LOW_WALL, (1, 0)) == 1
    assert cost((2, 1), Kind.BARS, (2, 3)) == 1
    assert cost((0, 3), Kind.HIGH_WALL, (0, 4)) == 2


def test_jump_cost_is_twice_the_distance_plus_the_height_change():
    assert cost((1, 1), Kind.JUMP, (3, 3)) == 2 * 2 + 0    # same height, 2 cells (diagonal)
    assert cost((1, 1), Kind.JUMP, (1, 4)) == 2 * 3 - 1    # 1 lower, 3 cells: the rules example, 5
    assert cost((1, 4), Kind.JUMP, (1, 2)) == 2 * 2 + 1    # 1 higher, 2 cells


# =============================================================================
# Legal actions
# =============================================================================
def test_legal_actions_full_list():
    """From (1,1) with 5 stamina, worked out by hand:
    walks to the 3 open same-height neighbours ((1,0) is behind a low wall);
    jumps of 2 down, 2 right, 2 diagonal over the pit (all cost 4) and 3 right onto (1,4),
    1 lower (reach (3-2)+2 = 3, cost 5); the low wall to (1,0); rest."""
    assert legal((1, 1)) == {
        ("WALK", (0, 1)), ("WALK", (2, 1)), ("WALK", (1, 2)),
        ("JUMP", (3, 1)), ("JUMP", (1, 3)), ("JUMP", (3, 3)), ("JUMP", (1, 4)),
        ("LOW_WALL", (1, 0)),
        ("REST", None),
    }


def test_actions_the_player_cannot_pay_for_are_not_legal():
    walks_and_rest = {("WALK", (0, 1)), ("WALK", (2, 1)), ("WALK", (1, 2)), ("REST", None)}
    assert legal((1, 1), stamina=3) == walks_and_rest | {("LOW_WALL", (1, 0))}   # jumps cost 4-5
    assert legal((1, 1), stamina=0) == walks_and_rest                          # low wall costs 1


def test_mid_turn_only_obstacles_or_end_turn():
    pstate = PlayerState((1, 1), 5, chain=1)
    assert legal((1, 1), chain=1) == {("LOW_WALL", (1, 0)), ("END_TURN", None)}
    assert not rules.must_end_turn(pstate, set(), STATS, WORLD)


def test_end_turn_is_forced_when_no_obstacle_can_be_paid():
    pstate = PlayerState((1, 1), 0, chain=1)
    assert legal((1, 1), stamina=0, chain=1) == {("END_TURN", None)}
    assert rules.must_end_turn(pstate, set(), STATS, WORLD)


def test_end_turn_only_mid_turn():
    assert rules.end_turn_action(PlayerState((1, 1), 5, chain=0)) is None
    assert ("END_TURN", None) not in legal((1, 1))


def test_walk_needs_an_open_edge_and_going_up_needs_a_high_wall():
    assert ("WALK", (1, 0)) not in legal((1, 1))       # low wall on the edge
    from_low = legal((1, 4))                           # (1,4) is 1 lower than (1,3) and (2,4)
    assert ("WALK", (1, 3)) not in from_low
    assert ("HIGH_WALL", (1, 3)) in from_low


def test_drop_two_levels_but_not_past_safe_drop():
    assert ("DROP", (4, 0)) in legal((3, 0))           # 2 lower, safe_drop 2
    assert ("WALK", (4, 0)) not in legal((3, 0))       # a walk goes at most 1 lower
    no_drop = replace(STATS, safe_drop=1)              # safe_drop < 2: no drop at all
    assert ("DROP", (4, 0)) not in legal((3, 0), stats=no_drop)
    assert not any(dest == (4, 4) for _, dest in legal((3, 4)))   # 3 lower: past safe_drop


def test_jumps_go_diagonally_and_over_pits():
    assert ("JUMP", (3, 3)) in legal((1, 1))           # diagonal, over the pit (2,2)


def test_jumps_are_blocked_by_walls_bars_and_higher_cells():
    assert ("JUMP", (1, 0)) not in legal((1, 2))       # crosses the low wall (1,0)-(1,1)
    assert ("JUMP", (2, 3)) not in legal((2, 1))       # crosses the bars (2,1)-(2,2)
    assert ("JUMP", (4, 3)) not in legal((4, 1))       # (4,2) is higher than the takeoff cell


def test_low_wall_cannot_lead_to_a_higher_cell():
    from_wall = legal((0, 3))
    assert ("LOW_WALL", (0, 4)) not in from_wall       # (0,4) is higher
    assert ("HIGH_WALL", (0, 4)) in from_wall          # but it can be climbed (2 <= climb)
    assert ("HIGH_WALL", (0, 4)) not in legal((0, 3), stats=replace(STATS, climb=1))


def test_high_wall_too_high_to_climb():
    assert ("HIGH_WALL", (4, 2)) not in legal((4, 1))  # 3 higher > climb 2


def test_bars_cross_the_pit_and_cost_stamina():
    assert ("BARS", (2, 3)) in legal((2, 1))
    assert ("BARS", (2, 3)) not in legal((2, 1), stamina=0)


def test_cells_held_by_other_players_are_blocked():
    assert ("WALK", (0, 1)) not in legal((1, 1), occupied={(0, 1)})
    assert ("BARS", (2, 3)) not in legal((2, 1), occupied={(2, 3)})


def test_diagonal_jumps_exist_so_the_heuristic_distance_is_chebyshev():
    """The search heuristics are admissible only because they use Chebyshev distance, which is
    right because jumps can go diagonally. If the rules drop diagonal jumps, this test fails:
    switch problems.search.heuristics.distance to manhattan."""
    assert ("JUMP", (3, 3)) in legal((1, 1))           # 2 rows and 2 columns in one jump
    assert distance((1, 1), (3, 3)) == 2               # ... so it covers 2 cells, not 4


# =============================================================================
# apply, end_turn, at_goal
# =============================================================================
def apply(pos, stamina, kind, dest=None, chain=0) -> PlayerState:
    return rules.apply(PlayerState(pos, stamina, chain), Action(kind, dest), STATS, WORLD)


def test_turn_ending_moves_pay_then_gain_one():
    assert apply((1, 1), 3, Kind.WALK, (0, 1)) == PlayerState((0, 1), 4, 0)
    assert apply((1, 1), 5, Kind.WALK, (0, 1)) == PlayerState((0, 1), 5, 0)    # capped at max
    assert apply((1, 1), 5, Kind.JUMP, (3, 3)) == PlayerState((3, 3), 2, 0)    # 5 - 4 + 1
    assert apply((3, 0), 2, Kind.DROP, (4, 0)) == PlayerState((4, 0), 3, 0)


def test_rest_gains_two():
    assert apply((1, 1), 2, Kind.REST) == PlayerState((1, 1), 4, 0)
    assert apply((1, 1), 4, Kind.REST) == PlayerState((1, 1), 5, 0)            # capped at max


def test_obstacles_pay_and_chain_without_gaining():
    assert apply((1, 1), 5, Kind.LOW_WALL, (1, 0)) == PlayerState((1, 0), 4, 1)
    assert apply((2, 1), 2, Kind.BARS, (2, 3)) == PlayerState((2, 3), 1, 1)
    assert apply((0, 3), 5, Kind.HIGH_WALL, (0, 4)) == PlayerState((0, 4), 3, 1)
    assert apply((1, 0), 4, Kind.LOW_WALL, (1, 1), chain=1).chain == 2         # chain counter grows


def test_end_turn_closes_the_chain():
    assert apply((1, 0), 4, Kind.END_TURN, chain=2) == PlayerState((1, 0), 5, 0)
    assert rules.end_turn(PlayerState((1, 0), 1, 3), STATS) == PlayerState((1, 0), 2, 0)
    assert rules.end_turn(PlayerState((1, 0), 1, 0), STATS, rested=True).stamina == 3


def test_only_obstacles_keep_the_turn_going():
    assert all(Action(k).ends_turn for k in (Kind.WALK, Kind.DROP, Kind.JUMP, Kind.REST, Kind.END_TURN))
    assert not any(Action(k).ends_turn for k in (Kind.LOW_WALL, Kind.BARS, Kind.HIGH_WALL))


def test_at_goal_needs_the_cell_and_no_chain():
    assert rules.at_goal(PlayerState((0, 0), 3, 0), (0, 0))
    assert not rules.at_goal(PlayerState((0, 0), 3, 1), (0, 0))   # mid-chain does not count
    assert not rules.at_goal(PlayerState((0, 1), 3, 0), (0, 0))
