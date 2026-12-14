"""MDP lens: ONE runner in the stochastic world (see CLAUDE.md, "MDP (stochastic)").

The five parts of the MDP:
  S      MDPState(pos, stamina, chain, skip), plus two absorbing states GOAL and DEAD.
           chain = obstacles crossed in the current turn (0 = not mid-turn),
           skip  = the runner slipped and loses its next turn.
  A      rules.legal_actions (no other players on the map); in a skip state the only
         action is LOSE_TURN.
  T      transitions(s, a) -> [(p, s')]: rules.apply for the normal outcome, plus the failures.
  R      reward(s, a, s'): living_reward for every turn that ends, plus goal_reward on
         reaching the goal or death_reward on dying.
  gamma  from the config's "mdp" block, or the --gamma flag.

Failures. ALL NUMBERS ARE PLACEHOLDERS read from the config's "probs" block; the rules
marked (PLACEHOLDER) below are our assumptions until the group decides them.
  - Slippery cell (grid value p): any move landing on it succeeds with probability p.
    Otherwise the move still happens, the turn ends (a chain breaks) and the runner
    loses the next turn (skip = True).
  - Jump of distance d fails with  jump_fail_base + jump_fail_per_cell * (d - 2).
    On failure the runner falls on one of the cells strictly between the takeoff and the
    landing cell; cell k (k = 1 .. d-1, counted from the takeoff) has weight k, so the
    cells near the end are more likely (PLACEHOLDER: linear weights). The stamina is paid
    and the turn ends. A pit, or a fall of more than safe_drop levels, kills the runner.
  - High wall fails with  high_wall_fail_low_stamina  when stamina <= low_stamina_threshold,
    else with  high_wall_fail.
  - Low wall fails with  low_wall_fail,  bars with  bars_fail.
  - Chains: every obstacle already crossed this turn adds  chain_penalty  (+10 points:
    20% -> 30% -> 40%).
  - A failed obstacle (PLACEHOLDER, "what a failed high wall does" is still open): the
    runner stays on its cell, pays the stamina, and the chain breaks (the turn ends).
  - noise (config "mdp" block, default 1): multiplies EVERY failure probability above, the
    slip chance 1 - p included (capped at 1). noise 0 = the deterministic world of the search
    lens, noise 2 = everything fails twice as often. Used for the noise sweep.
Only a failed jump can kill; every other outcome lands on a legal cell.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

import rules
from player import Player, PlayerState, Pos
from rules import Action, Kind, World

# The two absorbing states. Plain strings, so they print clearly and never equal an MDPState.
GOAL = "GOAL"
DEAD = "DEAD"

# In a skip state the runner loses its turn: nothing happens except the end of the turn.
# Shown as END_TURN in the viewer.
LOSE_TURN = Action(Kind.END_TURN)

# Config key of the base failure probability of each obstacle (high wall depends on stamina).
OBSTACLE_FAIL = {Kind.LOW_WALL: "low_wall_fail", Kind.BARS: "bars_fail"}


@dataclass(frozen=True, slots=True)  # frozen -> hashable: keys of V and of the policy
class MDPState:
    pos: Pos
    stamina: int
    chain: int = 0       # obstacles crossed this turn; 0 = not mid-turn
    skip: bool = False   # slipped: the next turn is lost

    @property
    def pstate(self) -> PlayerState:
        """The part the shared rules work on."""
        return PlayerState(self.pos, self.stamina, self.chain)

    @classmethod
    def of(cls, pstate: PlayerState, skip: bool = False) -> MDPState:
        return cls(pstate.pos, pstate.stamina, pstate.chain, skip)


def jump_line(src: Pos, dest: Pos) -> list[Pos]:
    """The cells strictly between src and dest on a straight (orthogonal or diagonal) jump."""
    distance = max(abs(dest[0] - src[0]), abs(dest[1] - src[1]))
    dr = (dest[0] - src[0]) // distance
    dc = (dest[1] - src[1]) // distance
    return [(src[0] + k * dr, src[1] + k * dc) for k in range(1, distance)]


class MDP:
    def __init__(self, world: World, runner: Player, goal: Pos, rewards: dict, gamma: float,
                 noise: float = 1.0):
        self.world = world
        self.runner = runner
        self.goal = goal
        self.goal_reward = rewards["goal_reward"]
        self.death_reward = rewards["death_reward"]
        self.living_reward = rewards["living_reward"]
        self.gamma = gamma
        self.noise = noise
        self.probs = world.probs
        self._model = None   # filled on first use by model()

    # =========================================================================
    # States and actions
    # =========================================================================
    def initial_state(self):
        return self._settle(PlayerState(self.runner.start, self.runner.stamina))

    @staticmethod
    def is_terminal(state) -> bool:
        return state in (GOAL, DEAD)

    def actions(self, state) -> list[Action]:
        if self.is_terminal(state):
            return []
        if state.skip:
            return [LOSE_TURN]
        return rules.legal_actions(state.pstate, set(), self.runner, self.world)

    def _settle(self, pstate: PlayerState, skip: bool = False):
        """Wrap a pstate as an MDP state; on the goal cell and not in a chain -> GOAL."""
        if rules.at_goal(pstate, self.goal):
            return GOAL
        return MDPState.of(pstate, skip)

    # =========================================================================
    # Transition model
    # =========================================================================
    def fail_prob(self, state: MDPState, action: Action) -> float:
        """Probability that the action itself fails (the slippery-cell slip is separate)."""
        p = self.probs
        if action.kind == Kind.JUMP:
            distance = max(abs(action.dest[0] - state.pos[0]), abs(action.dest[1] - state.pos[1]))
            fail = p["jump_fail_base"] + p["jump_fail_per_cell"] * (distance - 2)
        elif action.kind == Kind.HIGH_WALL:
            low = state.stamina <= p["low_stamina_threshold"]
            fail = p["high_wall_fail_low_stamina"] if low else p["high_wall_fail"]
        elif action.kind in OBSTACLE_FAIL:
            fail = p[OBSTACLE_FAIL[action.kind]]
        else:
            return 0.0      # walk, drop, rest, END_TURN never fail by themselves
        if not action.ends_turn:                       # an obstacle: chain penalty
            fail += p["chain_penalty"] * state.chain
        return min(max(fail * self.noise, 0.0), 1.0)

    def is_dead(self, src: Pos, cell: Pos) -> bool:
        """A fall from src onto cell kills: a pit, or more than safe_drop levels lower.
        Like the move rules, landing 1 level lower is always survivable (max(1, safe_drop))."""
        if rules.is_pit(self.world, cell):
            return True
        drop = rules.height(self.world, src) - rules.height(self.world, cell)
        return drop > max(1, self.runner.safe_drop)

    def transitions(self, state, action: Action) -> list[tuple[float, object]]:
        """Every outcome of the action as (probability, next state); probabilities sum to 1."""
        if state.skip:                        # lost turn: only the end of the turn happens
            return [(1.0, self._settle(rules.end_turn(state.pstate, self.runner)))]
        fail = self.fail_prob(state, action)
        outcomes = []
        if fail < 1:
            outcomes += self._success(state, action, 1 - fail)
        if fail > 0:
            outcomes += self._failure(state, action, fail)
        return outcomes

    def _success(self, state: MDPState, action: Action, p: float) -> list:
        """The action works (rules.apply); landing on a slippery cell may still slip."""
        moved = rules.apply(state.pstate, action, self.runner, self.world)
        slip = 0.0 if action.dest is None else 1 - rules.slip_success_prob(self.world, action.dest)
        stay = 1 - min(slip * self.noise, 1.0)
        outcomes = [(p * stay, self._settle(moved))]
        if stay < 1:
            # Slip: the move happened, but the turn ends now (a chain breaks) and the next is lost.
            ended = moved if action.ends_turn else rules.end_turn(moved, self.runner)
            outcomes.append((p * (1 - stay), self._settle(ended, skip=True)))
        return outcomes

    def _failure(self, state: MDPState, action: Action, p: float) -> list:
        """The action fails: a jump falls short, an obstacle leaves the runner where it is."""
        cost = rules.stamina_cost(state.pstate, action, self.runner, self.world)
        paid = PlayerState(state.pos, state.stamina - cost, state.chain)

        if action.kind != Kind.JUMP:          # failed obstacle (PLACEHOLDER rule, see top)
            return [(p, self._settle(rules.end_turn(paid, self.runner)))]

        cells = jump_line(state.pos, action.dest)
        total = sum(range(1, len(cells) + 1))           # weights 1, 2, ..., d-1
        outcomes = []
        for k, cell in enumerate(cells, start=1):
            q = p * k / total
            if self.is_dead(state.pos, cell):
                outcomes.append((q, DEAD))
            else:
                fallen = PlayerState(cell, paid.stamina, 0)
                outcomes.append((q, self._settle(rules.end_turn(fallen, self.runner))))
        return outcomes

    def intended(self, state, action: Action):
        """The next state if nothing goes wrong (the deterministic rules). A sampled outcome
        that differs from it means a failure or a slip happened."""
        if state.skip:
            return self.transitions(state, action)[0][1]
        return self._settle(rules.apply(state.pstate, action, self.runner, self.world))

    # =========================================================================
    # Rewards
    # =========================================================================
    def reward(self, state, action: Action, next_state) -> float:
        """living_reward for every turn that ends (like the search cost: obstacles inside a
        chain are free, the turn is paid when it ends), plus goal_reward or death_reward."""
        if next_state == GOAL:
            return self.living_reward + self.goal_reward
        if next_state == DEAD:
            return self.living_reward + self.death_reward
        return self.living_reward if next_state.chain == 0 else 0.0

    # =========================================================================
    # State space
    # =========================================================================
    def enumerate_states(self) -> list:
        """Every state reachable from the start (breadth-first, fixed order), terminals included."""
        start = self.initial_state()
        seen = {start}
        order = [start]
        queue = deque([start])
        while queue:
            s = queue.popleft()
            for a in self.actions(s):
                for _, s2 in self.transitions(s, a):
                    if s2 not in seen:
                        seen.add(s2)
                        order.append(s2)
                        queue.append(s2)
        return order

    def state_space_size(self) -> int:
        """Upper bound: n*m cells x (max_stamina+1) staminas x (max_stamina+1) chain values
        (every obstacle costs >= 1, so chain <= max_stamina) x 2 skip values, + GOAL and DEAD."""
        n, m = self.world.shape
        s = self.runner.max_stamina + 1
        return n * m * s * s * 2 + 2

    def model(self) -> dict:
        """The whole MDP as a table, computed once:
        model[s] = [(action, [(p, s', r), ...]), ...]  (empty list for GOAL and DEAD).
        Value and policy iteration only read this table."""
        if self._model is None:
            self._model = {}
            for s in self.enumerate_states():
                self._model[s] = [
                    (a, [(p, s2, self.reward(s, a, s2)) for p, s2 in self.transitions(s, a)])
                    for a in self.actions(s)
                ]
        return self._model


# =============================================================================
# Loading
# =============================================================================
def single_goal(world: World) -> Pos:
    """The MDP has one goal: the only -1 cell of the grid."""
    n, m = world.shape
    goals = [(r, c) for r in range(n) for c in range(m) if rules.is_goal_cell(world, (r, c))]
    if len(goals) != 1:
        raise ValueError(f"the map has {len(goals)} goal cells; set \"goal\": [r, c] in the "
                         f"config's \"mdp\" block to choose the MDP goal")
    return goals[0]


def load_mdp(path: str, gamma: float | None = None, living_reward: float | None = None,
             death_reward: float | None = None, goal_reward: float | None = None,
             noise: float | None = None) -> MDP:
    """Build the MDP from a config file. Uses the first runner; rewards, gamma and noise come
    from the "mdp" block. Any argument that is not None overrides the config value (this is how
    the demo flags and the experiment sweeps change them)."""
    world, runners, _ = rules.load_config(path)
    with open(path) as f:
        params = json.load(f)["mdp"]
    overrides = {"gamma": gamma, "living_reward": living_reward, "death_reward": death_reward,
                 "goal_reward": goal_reward, "noise": noise}
    params.update({k: v for k, v in overrides.items() if v is not None})
    goal = tuple(params["goal"]) if "goal" in params else single_goal(world)
    return MDP(world, runners[0], goal, params, params["gamma"], params.get("noise", 1.0))
