"""Costs and effects: what an action costs and what it does to a player's state."""
from __future__ import annotations

from dataclasses import replace

from player import Player, PlayerState, Pos

from .actions import Action, Kind
from .world import World, height

# Fixed stamina costs from the rules table (jumps are computed in jump_cost).
_FIXED_COST = {
    Kind.WALK: 0,
    Kind.DROP: 0,
    Kind.REST: 0,
    Kind.END_TURN: 0,
    Kind.LOW_WALL: 1,
    Kind.BARS: 1,
    Kind.HIGH_WALL: 2,
}


def jump_cost(src: Pos, dest: Pos, world: World) -> int:
    """2 x distance, then -1 if landing lower, +0 if same height, +1 if higher.
    Distance = number of cells moved along the straight line (max of the row and column gaps).
    TODO: confirm once the jump directions are decided (straight lines only?)."""
    distance = max(abs(dest[0] - src[0]), abs(dest[1] - src[1]))
    dh = height(world, dest) - height(world, src)  # -1, 0 or +1 for a legal jump
    return 2 * distance + dh


def stamina_cost(pstate: PlayerState, action: Action, stats: Player, world: World) -> int:
    """Stamina spent by the action.
    Walk, drop, rest, END_TURN: 0 | low wall, bars: 1 | high wall: 2 |
    jump: 2 x distance, then -1 if down, +0 if same, +1 if up."""
    if action.kind == Kind.JUMP:
        return jump_cost(pstate.pos, action.dest, world)
    return _FIXED_COST[action.kind]


def can_pay(pstate: PlayerState, action: Action, stats: Player, world: World) -> bool:
    """True if the player has enough stamina for the action."""
    return stamina_cost(pstate, action, stats, world) <= pstate.stamina


def apply(pstate: PlayerState, action: Action, stats: Player, world: World) -> PlayerState:
    """Deterministic result of a legal action: move, pay the stamina, update the chain;
    a turn-ending action also calls end_turn. Used directly by Search / Game and
    inside mdp.transitions / env.step.
    The action is assumed legal (it comes from moves.legal_actions)."""
    if action.kind == Kind.END_TURN:
        return end_turn(pstate, stats)
    if action.kind == Kind.REST:
        return end_turn(pstate, stats, rested=True)

    # Walk, drop, jump or obstacle: move to the destination and pay the stamina.
    moved = replace(
        pstate,
        pos=action.dest,
        stamina=pstate.stamina - stamina_cost(pstate, action, stats, world),
    )
    if action.ends_turn:                       # walk, drop, jump
        return end_turn(moved, stats)
    return replace(moved, chain=moved.chain + 1)  # obstacle: the chain goes on


def end_turn(pstate: PlayerState, stats: Player, rested: bool = False) -> PlayerState:
    """End of turn: +1 stamina (+2 in total for a rest), capped at max_stamina; chain reset to 0."""
    gain = 2 if rested else 1
    return replace(
        pstate,
        stamina=min(pstate.stamina + gain, stats.max_stamina),
        chain=0,
    )


def at_goal(pstate: PlayerState, cell: Pos) -> bool:
    """On the goal / checkpoint cell AND not in a chain."""
    return pstate.pos == cell and not pstate.mid_turn
