"""State of the search lens: only what changes from one move to the next."""
from __future__ import annotations

from dataclasses import dataclass, replace

Pos = tuple[int, int]


@dataclass(frozen=True, slots=True)  # frozen -> hashable, usable in the closed set
class SearchState:
    pos: Pos
    stamina: int
    visited: list[bool]            # bitmask: bit i = checkpoint i visited
    mid_turn: bool = False  # True while inside an obstacle chain

    def has_visited(self, i: int) -> bool:
        return self.visited[i]

    def mark_visited(self, i: int) -> SearchState:
        new_visited = list(self.visited)
        new_visited[i] = True
        return replace(self, visited=new_visited)