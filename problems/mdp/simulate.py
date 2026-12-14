"""Running a policy, or the deterministic search plan, in the stochastic world.

Every outcome is sampled with a random.Random(seed) created by the caller, never the
global `random`, so the same seed always gives the same episode.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from problems.mdp.mdp_problem import DEAD, GOAL, LOSE_TURN, MDP
from problems.search.fringes import UCSFringe
from problems.search.search_problem import SearchProblem, graph_search


@dataclass
class Episode:
    states: list                                  # s0, s1, ..., one more than actions
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    outcome: str = "max_steps"                    # goal | dead | max_steps | stuck

    @property
    def total_reward(self) -> float:
        return sum(self.rewards)

    @property
    def turns(self) -> int:
        """Turns taken: transitions that ended a turn (the search path cost)."""
        return sum(1 for s in self.states[1:] if s in (GOAL, DEAD) or s.chain == 0)


def sample(outcomes: list, rng: random.Random):
    """Draw one next state from [(p, s'), ...]."""
    u = rng.random()
    acc = 0.0
    for p, s2 in outcomes:
        acc += p
        if u < acc:
            return s2
    return outcomes[-1][1]                        # rounding: acc may end at 0.9999999


def run_episode(mdp: MDP, choose, rng: random.Random, max_steps: int) -> Episode:
    """choose(state) -> action, or None when it has nothing to do (episode 'stuck')."""
    s = mdp.initial_state()
    ep = Episode([s])
    for _ in range(max_steps):
        if mdp.is_terminal(s):
            break
        a = choose(s)
        if a is None:
            ep.outcome = "stuck"
            return ep
        s2 = sample(mdp.transitions(s, a), rng)
        ep.actions.append(a)
        ep.rewards.append(mdp.reward(s, a, s2))
        ep.states.append(s2)
        s = s2
    if s == GOAL:
        ep.outcome = "goal"
    elif s == DEAD:
        ep.outcome = "dead"
    return ep


def simulate_policy(mdp: MDP, policy: dict, seed: int, max_steps: int) -> Episode:
    """Follow pi(s) from the start; the policy reacts to every outcome."""
    return run_episode(mdp, policy.get, random.Random(seed), max_steps)


def simulate_plan(mdp: MDP, plan: list, seed: int, max_steps: int) -> Episode:
    """Follow the search plan blindly (open loop). A lost turn is forced by the world and
    does not use up a plan step. The episode is 'stuck' when the next planned action is not
    legal any more (a failure moved the runner) or the plan ran out before the goal."""
    steps = iter(plan)

    def choose(s):
        if s.skip:
            return LOSE_TURN
        a = next(steps, None)
        return a if a in mdp.actions(s) else None

    return run_episode(mdp, choose, random.Random(seed), max_steps)


def search_plan(mdp: MDP) -> list:
    """The optimal deterministic plan to the MDP goal (UCS, fewest turns), as a list of actions.
    Empty if the goal cannot be reached."""
    problem = SearchProblem(mdp.world, [mdp.runner], [mdp.goal])
    node, _ = graph_search(problem, UCSFringe())
    return [] if node is None else node.path()


def compare_plan_and_policy(mdp: MDP, plan: list, policy: dict, episodes: int,
                            seed: int, max_steps: int) -> dict:
    """Run both for `episodes` episodes. Episode i uses seed + i for BOTH, so they face the
    same random numbers. Returns, for 'plan' and 'policy': goal / dead / stuck / timeout
    rates, mean total reward and mean turns over the episodes that reached the goal."""
    results = {}
    for name, run in (("plan", lambda i: simulate_plan(mdp, plan, seed + i, max_steps)),
                      ("policy", lambda i: simulate_policy(mdp, policy, seed + i, max_steps))):
        eps = [run(i) for i in range(episodes)]
        rate = lambda outcome: sum(e.outcome == outcome for e in eps) / episodes
        reached = [e.turns for e in eps if e.outcome == "goal"]
        results[name] = {
            "goal": rate("goal"), "dead": rate("dead"),
            "stuck": rate("stuck"), "max_steps": rate("max_steps"),
            "mean_reward": sum(e.total_reward for e in eps) / episodes,
            "mean_turns_to_goal": sum(reached) / len(reached) if reached else None,
        }
    return results
