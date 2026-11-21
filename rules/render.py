"""Display: the only rules file that will import matplotlib,
so the algorithms and the tests never need to load it."""
from __future__ import annotations

from player import Pos

from .world import World


def render(world: World, path: list[Pos] | None = None, policy: dict | None = None) -> None:
    """Draw the map with matplotlib, optionally with a path (Search / Game)
    or a policy (MDP / RL) drawn on top."""
    raise NotImplementedError
