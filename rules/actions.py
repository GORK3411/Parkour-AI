"""Actions: a small, immutable intent (what kind of move, where it lands)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from player import Pos


class Kind(Enum):
    WALK = "walk"
    DROP = "drop"
    JUMP = "jump"
    REST = "rest"
    LOW_WALL = "low_wall"
    BARS = "bars"
    HIGH_WALL = "high_wall"
    END_TURN = "end_turn"  # closes an obstacle chain


@dataclass(frozen=True)  # hashable: closed sets, Q-tables, policies
class Action:
    """A small, immutable intent: what kind of move and where it lands.
    No cost inside (see effects.stamina_cost) and no player inside (the state says who acts)."""
    kind: Kind
    dest: Pos | None = None  # None for REST and END_TURN

    @property
    def ends_turn(self) -> bool:
        """True for walk, drop, jump, rest and END_TURN; False for obstacles (they chain)."""
        return self.kind not in (Kind.LOW_WALL, Kind.BARS, Kind.HIGH_WALL)
