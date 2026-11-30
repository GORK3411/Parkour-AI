"""A player in two parts:

- Player:      fixed stats (from the config), never change during an episode.
- PlayerState: what changes from one move to the next (the `pstate` of CLAUDE.md).
               The shared rules (rules.legal_actions, rules.apply, ...) work on it,
               and every lens wraps one or more of them in its own state.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

Pos = tuple[int, int]


@dataclass(frozen=True)
class Player:
    climb: int        # max height difference climbable with a high wall
    max_stamina: int  # stamina cap
    jump_length: int  # used in jump distance, must be >= 2
    safe_drop: int    # max levels a move may land lower; below 2 -> no drop possible
    start: Pos        # starting cell (row, col)
    stamina: int      # starting stamina, 0 .. max_stamina

    def __post_init__(self):
        if self.climb < 1:
            raise ValueError("climb must be >= 1")
        if self.max_stamina < 0:
            raise ValueError("max_stamina must be >= 0")
        if not 0 <= self.stamina <= self.max_stamina:
            raise ValueError("stamina must be between 0 and max_stamina")
        if self.jump_length < 2:
            raise ValueError("jump_length must be >= 2")
        if self.safe_drop < 0:
            raise ValueError("safe_drop must be >= 0")

    @property
    def can_drop(self) -> bool:
        """A drop goes 2 to safe_drop levels lower, so it needs safe_drop >= 2."""
        return self.safe_drop >= 2

    @classmethod
    def from_dict(cls, entry: dict) -> Player:
        """One player from its config entry.
        JSON has no tuples, so `start` arrives as a list: turn it into a tuple
        (positions must be hashable to be used in states)."""
        entry = dict(entry, start=tuple(entry["start"]))
        return cls(**entry)

    @classmethod
    def from_file(cls, path: str, role: str = "runners") -> list[Player]:
        """Load every player of a role from a JSON config.

        The number of players is set by the config, e.g.
            {"runners": [{"start": [0, 0], "stamina": 5, "climb": 2, "max_stamina": 5,
                          "jump_length": 2, "safe_drop": 2}, ...],
             "chasers": [...]}
        A single object instead of a list is accepted as one player.
        """
        with open(path) as f:
            stats = json.load(f)[role]
        if isinstance(stats, dict):
            stats = [stats]
        return [cls.from_dict(s) for s in stats]


@dataclass(frozen=True, slots=True)  # frozen -> hashable (closed sets, Q-tables, policies)
class PlayerState:
    pos: Pos       # (row, col)
    stamina: int   # current stamina, 0 .. max_stamina
    chain: int = 0 # obstacles crossed in the current turn; 0 = not mid-turn
    #   Search / Game only need a mid-turn flag (chain is 0 or 1).
    #   MDP / RL use the full counter (+10 points of failure per extra obstacle).
    #   rules.end_turn() resets it to 0.

    @property
    def mid_turn(self) -> bool:
        """True while inside an obstacle chain: only obstacles or END_TURN are legal."""
        return self.chain > 0

    def as_flag(self) -> PlayerState:
        """Collapse the chain counter to a 0/1 flag (minimal state for Search / Game)."""
        return replace(self, chain=1 if self.chain > 0 else 0)
