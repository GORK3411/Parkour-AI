"""World (map + heights + obstacles + probabilities) loaded from the config, and cell / edge helpers.

grid    n x m    cell type: 0 pit | -1 goal | 0 < p < 1 slippery | >= 1 ground
heights n x m    ground height of every cell (read by height(); ignored for pits)
h_edges n x (m-1)  obstacle between (r, c) and (r, c+1)
v_edges (n-1) x m  obstacle between (r, c) and (r+1, c)
Edge values: 0 nothing | 1 low wall | 2 bars
High walls are not stored: they appear between neighbouring cells of different heights.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from player import Player, Pos

# Cell-type and edge values (from the rules)
PIT = 0
GOAL = -1
NO_EDGE = 0
LOW_WALL = 1
BARS = 2

# The 4 orthogonal directions (row step, column step)
ORTHOGONAL = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class World:
    grid: np.ndarray     # n x m cell types
    heights: np.ndarray  # n x m ground heights
    h_edges: np.ndarray  # n x (m-1) edges between left-right neighbours
    v_edges: np.ndarray  # (n-1) x m edges between up-down neighbours
    probs: dict          # rule-wide failure probabilities (jump, high wall, chain), MDP / RL only

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid.shape


def _players(config: dict, role: str) -> list[Player]:
    """Players of one role ("runners" or "chasers"); a single object counts as one player."""
    stats = config.get(role, [])
    if isinstance(stats, dict):
        stats = [stats]
    return [Player.from_dict(s) for s in stats]


def load_config(path: str) -> tuple[World, list[Player], list[Player]]:
    """Read the config file: map, heights, edges, probabilities, runners' and chasers' stats.
    Returns (world, runners, chasers)."""
    with open(path) as f:
        config = json.load(f)

    grid = np.array(config["grid"], dtype=float)
    heights = np.array(config["heights"], dtype=int)
    h_edges = np.array(config["h_edges"], dtype=int)
    v_edges = np.array(config["v_edges"], dtype=int)
    n, m = grid.shape

    # Check that every array has the right shape for an n x m map.
    expected = {"heights": (heights, (n, m)), "h_edges": (h_edges, (n, m - 1)), "v_edges": (v_edges, (n - 1, m))}
    for name, (array, shape) in expected.items():
        if array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, expected {shape}")

    world = World(grid, heights, h_edges, v_edges, config.get("probs", {}))
    return world, _players(config, "runners"), _players(config, "chasers")


# =============================================================================
# Cell and edge helpers
# =============================================================================
def in_bounds(world: World, cell: Pos) -> bool:
    """True if `cell` is inside the n x m map."""
    n, m = world.shape
    return 0 <= cell[0] < n and 0 <= cell[1] < m


def neighbours(world: World, cell: Pos) -> list[Pos]:
    """The (up to 4) orthogonal neighbours of `cell` that are inside the map."""
    r, c = cell
    candidates = [(r + dr, c + dc) for dr, dc in ORTHOGONAL]
    return [nb for nb in candidates if in_bounds(world, nb)]


def is_pit(world: World, cell: Pos) -> bool:
    """Cell value 0."""
    return world.grid[cell] == PIT


def is_goal_cell(world: World, cell: Pos) -> bool:
    """Cell value -1."""
    return world.grid[cell] == GOAL


def is_slippery(world: World, cell: Pos) -> bool:
    """Cell value strictly between 0 and 1."""
    return 0 < world.grid[cell] < 1


def slip_success_prob(world: World, cell: Pos) -> float:
    """Probability that a move onto a slippery cell succeeds (the cell value p); 1 otherwise."""
    return float(world.grid[cell]) if is_slippery(world, cell) else 1.0


def height(world: World, cell: Pos) -> int:
    """Ground height of a cell, read from the separate heights array."""
    return int(world.heights[cell])


def edge(world: World, a: Pos, b: Pos) -> int:
    """Obstacle stored on the edge between orthogonal neighbours a and b (0, 1 or 2)."""
    (r1, c1), (r2, c2) = a, b
    if r1 == r2 and abs(c1 - c2) == 1:          # same row: left-right edge
        return int(world.h_edges[r1, min(c1, c2)])
    if c1 == c2 and abs(r1 - r2) == 1:          # same column: up-down edge
        return int(world.v_edges[min(r1, r2), c1])
    raise ValueError(f"{a} and {b} are not orthogonal neighbours")


def has_high_wall(world: World, a: Pos, b: Pos) -> bool:
    """A high wall stands between neighbours a and b when their heights differ."""
    return height(world, a) != height(world, b)


def is_free(cell: Pos, occupied: set[Pos]) -> bool:
    """Shared-cells rule: a player cannot move onto a cell held by another player
    (the chaser-tags-runner exception is handled by the game lens)."""
    return cell not in occupied
