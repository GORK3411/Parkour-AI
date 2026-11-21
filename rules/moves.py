"""Legal actions: what the acting player may do now (one generator per action kind).

Every generator proposes candidate actions and keeps those that pass `_can_land`
(the checks common to every move) plus its own conditions.
"""
from __future__ import annotations

from player import Player, PlayerState, Pos

from .actions import Action, Kind
from .effects import can_pay
from .world import (
    BARS, LOW_WALL, NO_EDGE, ORTHOGONAL, World,
    edge, height, in_bounds, is_free, is_pit, neighbours,
)

# The 8 jump directions: orthogonal + diagonal
ALL_DIRECTIONS = ORTHOGONAL + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _can_land(pstate: PlayerState, action: Action, occupied: set[Pos], stats: Player, world: World) -> bool:
    """Checks shared by every move with a destination:
    inside the map, not a pit, not held by another player, affordable,
    and not more than safe_drop levels lower (1 lower is always fine)."""
    dest = action.dest
    if not in_bounds(world, dest) or is_pit(world, dest) or not is_free(dest, occupied):
        return False
    if height(world, pstate.pos) - height(world, dest) > max(1, stats.safe_drop):
        return False
    return can_pay(pstate, action, stats, world)


def _keep(candidates: list[Action], pstate, occupied, stats, world) -> list[Action]:
    """Keep only the candidates that pass the common landing checks."""
    return [a for a in candidates if _can_land(pstate, a, occupied, stats, world)]


# =============================================================================
# Entry points
# =============================================================================
def _obstacle_actions(pstate, occupied, stats, world) -> list[Action]:
    return (low_wall_actions(pstate, occupied, stats, world)
            + bars_actions(pstate, occupied, stats, world)
            + high_wall_actions(pstate, occupied, stats, world))


def legal_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Every action the acting player may take now.
    Mid-turn: only obstacles or END_TURN. Otherwise: walk, drop, jump, rest, obstacles.
    An action the player cannot pay for is not legal (see effects.can_pay)."""
    if pstate.mid_turn:
        return _obstacle_actions(pstate, occupied, stats, world) + [end_turn_action(pstate)]
    return (walk_actions(pstate, occupied, stats, world)
            + drop_actions(pstate, occupied, stats, world)
            + jump_actions(pstate, occupied, stats, world)
            + _obstacle_actions(pstate, occupied, stats, world)
            + [rest_action(pstate)])


def must_end_turn(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> bool:
    """Mid-turn and no further obstacle can be paid for: END_TURN is forced."""
    return pstate.mid_turn and not _obstacle_actions(pstate, occupied, stats, world)


# =============================================================================
# Turn-ending moves
# =============================================================================
def walk_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Walk 1 cell to a neighbour at the same height or 1 lower, with no obstacle on the edge.
    Cost 0, ends the turn."""
    h = height(world, pstate.pos)
    candidates = [Action(Kind.WALK, nb) for nb in neighbours(world, pstate.pos)
                  if edge(world, pstate.pos, nb) == NO_EDGE
                  and h - height(world, nb) in (0, 1)]
    return _keep(candidates, pstate, occupied, stats, world)


def drop_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Drop to a neighbour 2 to safe_drop levels lower (none if safe_drop < 2),
    with no obstacle on the edge. Cost 0, ends the turn."""
    if not stats.can_drop:
        return []
    h = height(world, pstate.pos)
    candidates = [Action(Kind.DROP, nb) for nb in neighbours(world, pstate.pos)
                  if edge(world, pstate.pos, nb) == NO_EDGE
                  and 2 <= h - height(world, nb) <= stats.safe_drop]
    return _keep(candidates, pstate, occupied, stats, world)


def jump_distance(world: World, src: Pos, dst: Pos, stats: Player) -> int:
    """Max jump reach from src to dst: (h_src - h_dst) + jump_length."""
    return (height(world, src) - height(world, dst)) + stats.jump_length


def _step_blocked(world: World, a: Pos, b: Pos) -> bool:
    """True if one step of a jump, from a to the next cell b, crosses an obstacle.
    Orthogonal step: the edge between a and b must be empty.
    Diagonal step: no edge lies between diagonal cells, so (our assumption) the step is
    blocked only if BOTH L-shaped routes around the corner cross an obstacle."""
    if a[0] == b[0] or a[1] == b[1]:
        return edge(world, a, b) != NO_EDGE
    side1, side2 = (a[0], b[1]), (b[0], a[1])
    route1_blocked = edge(world, a, side1) != NO_EDGE or edge(world, side1, b) != NO_EDGE
    route2_blocked = edge(world, a, side2) != NO_EDGE or edge(world, side2, b) != NO_EDGE
    return route1_blocked and route2_blocked


def jump_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Jump in a straight line (8 directions) over d >= 2 cells, landing at current height
    -1, same or +1, with d <= jump_distance. Ends the turn.
    Blocked by a cell in between higher than the takeoff cell, or by a low wall / bars
    on a crossed edge."""
    src = pstate.pos
    h = height(world, src)
    max_reach = 1 + stats.jump_length  # the longest any jump can be (landing 1 lower)
    candidates = []
    for dr, dc in ALL_DIRECTIONS:
        prev = src
        for d in range(1, max_reach + 1):
            cell = (src[0] + d * dr, src[1] + d * dc)
            if not in_bounds(world, cell) or _step_blocked(world, prev, cell):
                break  # off the map or an obstacle: no longer jump in this direction
            if d >= 2 and height(world, cell) - h in (-1, 0, 1) \
                    and d <= jump_distance(world, src, cell, stats):
                candidates.append(Action(Kind.JUMP, cell))
            if not is_pit(world, cell) and height(world, cell) > h:
                break  # a higher cell blocks any longer jump in this direction
            prev = cell
    return _keep(candidates, pstate, occupied, stats, world)


def rest_action(pstate: PlayerState) -> Action:
    """Stay in place; recovers 2 stamina in total. Ends the turn."""
    return Action(Kind.REST)


# =============================================================================
# Obstacles (they chain: the turn goes on until END_TURN)
# =============================================================================
def low_wall_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Cross a low wall to the next cell (not higher than the current cell). Cost 1, chains."""
    h = height(world, pstate.pos)
    candidates = [Action(Kind.LOW_WALL, nb) for nb in neighbours(world, pstate.pos)
                  if edge(world, pstate.pos, nb) == LOW_WALL
                  and height(world, nb) <= h]
    return _keep(candidates, pstate, occupied, stats, world)


def bars_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Move 2 cells in a straight line along bars, over gaps and pits
    (landing not higher than the current cell). Cost 1, chains.
    The bars are the edge between the current cell and the middle cell; the middle
    cell may be a pit or held by another player (it is passed over)."""
    r, c = pstate.pos
    h = height(world, pstate.pos)
    candidates = []
    for dr, dc in ORTHOGONAL:
        mid, dest = (r + dr, c + dc), (r + 2 * dr, c + 2 * dc)
        if in_bounds(world, mid) and in_bounds(world, dest) \
                and edge(world, pstate.pos, mid) == BARS \
                and height(world, dest) <= h:
            candidates.append(Action(Kind.BARS, dest))
    return _keep(candidates, pstate, occupied, stats, world)


def high_wall_actions(pstate: PlayerState, occupied: set[Pos], stats: Player, world: World) -> list[Action]:
    """Climb a high wall to a neighbour 1 to `climb` levels higher. Cost 2, chains."""
    h = height(world, pstate.pos)
    candidates = [Action(Kind.HIGH_WALL, nb) for nb in neighbours(world, pstate.pos)
                  if 1 <= height(world, nb) - h <= stats.climb]
    return _keep(candidates, pstate, occupied, stats, world)


def end_turn_action(pstate: PlayerState) -> Action | None:
    """END_TURN, only available mid-turn (after an obstacle); None otherwise."""
    return Action(Kind.END_TURN) if pstate.mid_turn else None
