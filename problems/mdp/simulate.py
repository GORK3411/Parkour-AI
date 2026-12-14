"""Running a policy, or the deterministic search plan, in the stochastic world.

Every outcome is sampled with a random.Random(seed) created by the caller, never the
global `random`, so the same seed always gives the same episode.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from problems.mdp.mdp_problem import DEAD, GOAL, LOSE_TURN, MDP
from problems.search.fringes import UCSFringe
from problems.search.search_problem import SearchProblem, graph_search


@dataclass
class Episode:
    states: list                                  # s0, s1, ..., one more than actions
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    outcome: str = "max_steps"                    # goal | dead | max_steps | stuck
    replans: int = 0                              # searches run after the first (replanning only)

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


def search_plan(mdp: MDP, state=None) -> list:
    """The optimal deterministic plan to the MDP goal (UCS, fewest turns), as a list of actions,
    from `state` (default: the start). Empty if the goal cannot be reached.
    The search lens starts every runner between turns, so `state` must not be mid-turn
    (it never is when we replan: every failure ends the turn)."""
    runner = mdp.runner
    if state is not None:
        runner = replace(runner, start=state.pos, stamina=state.stamina)
    problem = SearchProblem(mdp.world, [runner], [mdp.goal])
    node, _ = graph_search(problem, UCSFringe())
    return [] if node is None else node.path()


def simulate_replanning(mdp: MDP, seed: int, max_steps: int) -> Episode:
    """The search plan with a plan B: follow it while every outcome is the intended one;
    as soon as an outcome differs (a slip, a failed jump or obstacle), search again from
    where the runner really is and follow the new plan. A lost turn is forced by the world.
    The episode is 'stuck' only if no route to the goal exists any more.
    Unlike the MDP policy, every new plan still assumes that nothing will fail."""
    plans = {}                     # state -> plan from it (search is deterministic: cache it)
    todo, expected, searches = [], None, 0

    def choose(s):
        nonlocal todo, expected, searches
        if s.skip:                 # the world takes this turn; replan afterwards
            expected = None
            return LOSE_TURN
        if s != expected or not todo:          # start, or things did not go as planned
            if s.chain:            # cannot happen (a failure ends the turn), but never plan mid-chain
                return None
            if s not in plans:
                plans[s] = search_plan(mdp, s)
            todo = list(plans[s])
            searches += 1
            if not todo:
                return None        # no route to the goal from here
        a = todo.pop(0)
        expected = mdp.intended(s, a)
        return a

    ep = run_episode(mdp, choose, random.Random(seed), max_steps)
    ep.replans = max(0, searches - 1)
    return ep


def compare_plan_and_policy(mdp: MDP, plan: list, policy: dict, episodes: int,
                            seed: int, max_steps: int) -> dict:
    """Run the blind plan, the replanning plan and the policy for `episodes` episodes each.
    Episode i uses seed + i for ALL three, so they face the same random numbers.
    Returns, for 'plan', 'replan' and 'policy': goal / dead / stuck / max_steps rates, mean
    total reward, mean turns over the episodes that reached the goal, mean replans."""
    runs = {
        "plan": lambda i: simulate_plan(mdp, plan, seed + i, max_steps),
        "replan": lambda i: simulate_replanning(mdp, seed + i, max_steps),
        "policy": lambda i: simulate_policy(mdp, policy, seed + i, max_steps),
    }
    results = {}
    for name, run in runs.items():
        eps = [run(i) for i in range(episodes)]
        rate = lambda outcome: sum(e.outcome == outcome for e in eps) / episodes
        reached = [e.turns for e in eps if e.outcome == "goal"]
        results[name] = {
            "goal": rate("goal"), "dead": rate("dead"),
            "stuck": rate("stuck"), "max_steps": rate("max_steps"),
            "mean_reward": sum(e.total_reward for e in eps) / episodes,
            "mean_turns_to_goal": sum(reached) / len(reached) if reached else None,
            "mean_replans": sum(e.replans for e in eps) / episodes,
        }
    return results
