"""The RL environment: the MDP of problems/mdp, hidden behind reset() and step(action).

The agent never sees T or R. It only gets, at each step, the state it is in, the legal
actions there (the rules of movement are public, the probabilities are not), and the reward
and next state the world returns. Inside, step() samples one outcome from mdp.transitions,
with a random.Random(seed) of its own, so the same seed always gives the same run.
"""
from __future__ import annotations

import json
import random

from problems.mdp import MDP, load_mdp
from problems.mdp.simulate import sample


class ParkourEnv:
    def __init__(self, mdp: MDP, seed: int):
        self._mdp = mdp                    # hidden: the agent must not read it
        self._rng = random.Random(seed)
        self.state = None
        # The world's own lookup tables, filled on first use (speed only: same answers as
        # mdp.actions / mdp.transitions / mdp.reward, computed once per state or pair).
        self._actions = {}
        self._outcomes = {}

    @property
    def gamma(self) -> float:
        """The discount of the task (part of the problem statement, not of the model)."""
        return self._mdp.gamma

    def reset(self):
        """Put the runner back on its start cell; returns the start state."""
        self.state = self._mdp.initial_state()
        return self.state

    def actions(self, state) -> list:
        """Legal actions in `state` (empty in a terminal state)."""
        if state not in self._actions:
            self._actions[state] = self._mdp.actions(state)
        return self._actions[state]

    def step(self, action):
        """Do `action` in the current state. Returns (next_state, reward, done)."""
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        if self._mdp.is_terminal(self.state):
            raise RuntimeError("the episode is over: call reset()")
        if action not in self.actions(self.state):
            raise ValueError(f"{action} is not legal in {self.state}")
        s = self.state
        if (s, action) not in self._outcomes:
            self._outcomes[(s, action)] = [(p, s2, self._mdp.reward(s, action, s2))
                                           for p, s2 in self._mdp.transitions(s, action)]
        outcomes = self._outcomes[(s, action)]
        k = sample([(p, i) for i, (p, _, _) in enumerate(outcomes)], self._rng)
        _, s2, reward = outcomes[k]
        self.state = s2
        return s2, reward, self._mdp.is_terminal(s2)


def load_env(path: str, seed: int, **overrides) -> ParkourEnv:
    """The environment for a config file. `overrides` as in load_mdp (gamma, living_reward,
    death_reward, goal_reward, noise); None keeps the config's value."""
    return ParkourEnv(load_mdp(path, **overrides), seed)


def load_rl_settings(path: str) -> dict:
    """The config's "rl" block (hyperparameters, seeds, evaluation settings), without comments."""
    with open(path) as f:
        block = json.load(f).get("rl")
    if block is None:
        raise ValueError(f"{path} has no \"rl\" block")
    return {k: v for k, v in block.items() if not k.startswith("_")}
