"""Shared movement rules, written once and used by every lens.

Each lens (search, game, MDP, RL) only adds its own state, goal / terminal test
and algorithms on top of these functions, so changing a value in the config
changes every lens at once.

The rules work on ONE player's state (`pstate`, see player.PlayerState) plus:
  - `world`    : the map, the obstacles and the probabilities (from the config)
  - `stats`    : the acting player's fixed stats (player.Player)
  - `occupied` : the cells held by the other players (shared-cells rule)

Files (imports go one way only: actions -> world -> effects -> moves):
  actions.py  Kind, Action
  world.py    World, load_config, cell and edge helpers
  effects.py  stamina_cost, can_pay, apply, end_turn, at_goal
  moves.py    legal_actions, must_end_turn, one generator per action kind
  render.py   render (matplotlib)

Everything is re-exported here, so lenses can simply write `rules.apply(...)`.

NOTE: every function is only a stub (signature + docstring), not implemented yet.
"""
from .actions import Action, Kind
from .world import (
    World, load_config, in_bounds, neighbours, is_pit, is_goal_cell, is_slippery,
    slip_success_prob, height, edge, has_high_wall, is_free,
)
from .effects import stamina_cost, can_pay, apply, end_turn, at_goal
from .moves import (
    legal_actions, must_end_turn, walk_actions, drop_actions, jump_distance, jump_actions,
    rest_action, low_wall_actions, bars_actions, high_wall_actions, end_turn_action,
)
from .render import render

__all__ = [
    "Action", "Kind",
    "World", "load_config", "in_bounds", "neighbours", "is_pit", "is_goal_cell", "is_slippery",
    "slip_success_prob", "height", "edge", "has_high_wall", "is_free",
    "stamina_cost", "can_pay", "apply", "end_turn", "at_goal",
    "legal_actions", "must_end_turn", "walk_actions", "drop_actions", "jump_distance", "jump_actions",
    "rest_action", "low_wall_actions", "bars_actions", "high_wall_actions", "end_turn_action",
    "render",
]
