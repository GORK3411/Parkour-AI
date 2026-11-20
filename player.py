"""Fixed stats of a player (runner or chaser). Position and stamina live in the state."""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Player:
    climb: int        # max height difference climbable with a high wall
    max_stamina: int  # stamina cap
    jump_length: int  # used in jump distance, must be >= 2
    safe_drop : int   # maximum height difference the player can jump from
    def __post_init__(self):
        if self.climb < 1:
            raise ValueError("climb must be >= 1")
        if self.max_stamina < 0:
            raise ValueError("max_stamina must be >= 0")
        if self.jump_length < 2:
            raise ValueError("jump_length must be >= 2")

    @classmethod
    def from_file(cls, path: str, role: str = "runner") -> Player:
        with open(path) as f:
            return cls(**json.load(f)[role])