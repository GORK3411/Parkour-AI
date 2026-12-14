"""Grading the learned policy with the model. Used by the experiments, tests and demo, NEVER by
the agent: "the model grades the agent, it never trains it".

regret(s0) = V^{pi*}(s0) - V^{pi_Q}(s0)
  pi*   = the policy value iteration extracts (run with a tight theta_vi);
  pi_Q  = the agent's greedy policy;
  both values come from the same exact evaluator below (same theta, same start, same cap), so
  evaluating pi* against itself gives exactly 0.
Precision: each evaluation is within theta_eval*gamma/(1-gamma) of the true value, and pi* is
optimal up to 2*theta_vi*gamma/(1-gamma), so a regret within
    regret_bound = 2*gamma/(1-gamma) * (theta_eval + theta_vi)
of 0 is reported as 0 (it can read slightly below 0 otherwise).
"""
from __future__ import annotations

from problems.mdp import MDP, extract_policy, value_iteration
from problems.mdp.solvers import q_value


class NotConverged(RuntimeError):
    """Policy evaluation stopped at max_iter before the change fell below theta."""


def regret_bound(gamma: float, theta_eval: float, theta_vi: float) -> float:
    return 2 * gamma / (1 - gamma) * (theta_eval + theta_vi)


def check_settings(mdp: MDP, rl: dict) -> None:
    """The evaluation needs gamma < 1 (a looping policy then has a finite value), a non-terminal
    state always has an action, and the reporting tolerance covers the precision bound."""
    if not mdp.gamma < 1:
        raise ValueError(f"RL evaluation needs gamma < 1, got {mdp.gamma}")
    if any(not choices for s, choices in mdp.model().items() if not mdp.is_terminal(s)):
        raise ValueError("a non-terminal state has no legal action")
    bound = regret_bound(mdp.gamma, rl["theta_eval"], rl["theta_vi"])
    if rl["regret_tolerance"] < bound:
        raise ValueError(f"regret_tolerance {rl['regret_tolerance']} is below the bound {bound:.2e}")


def evaluate_exactly(mdp: MDP, policy: dict, theta: float, max_iter: int) -> dict:
    """V^pi for every state: the same sweep as solvers.evaluate_policy (all states at once,
    V(s) = sum p * (r + gamma * V(s'))), started from 0, but it raises NotConverged instead of
    returning a number that has not converged."""
    model = mdp.model()
    outcomes_of = {s: dict(choices) for s, choices in model.items()}   # s -> {a: outcomes}
    V = {s: 0.0 for s in model}
    for _ in range(max_iter):
        new_V = {s: (q_value(mdp, outcomes_of[s][policy[s]], V) if s in policy else 0.0)
                 for s in model}
        delta = max(abs(new_V[s] - V[s]) for s in model)
        V = new_V
        if delta < theta:
            return V
    raise NotConverged(f"policy evaluation did not reach theta {theta} in {max_iter} sweeps")


def optimal_policy(mdp: MDP, theta_vi: float, max_iter: int) -> dict:
    """pi*: value iteration with a tight theta, then the greedy policy of its V."""
    return extract_policy(mdp, value_iteration(mdp, theta_vi, max_iter).V)


def regret(mdp: MDP, policy: dict, reference: dict, rl: dict) -> tuple[float, float, float]:
    """(V^{pi*}(s0), V^{pi}(s0), regret), the regret set to 0 inside regret_tolerance."""
    s0 = mdp.initial_state()
    v_ref = evaluate_exactly(mdp, reference, rl["theta_eval"], rl["eval_max_iter"])[s0]
    v_pi = evaluate_exactly(mdp, policy, rl["theta_eval"], rl["eval_max_iter"])[s0]
    gap = v_ref - v_pi
    return v_ref, v_pi, (0.0 if abs(gap) <= rl["regret_tolerance"] else gap)


def agreement(mdp: MDP, policy: dict, reference: dict, V_ref: dict, tie_tolerance: float) -> tuple[int, int]:
    """(same, compared) over the states pi* can reach from s0 (following every possible outcome),
    counting only states where pi*'s action is the unique best one (by more than tie_tolerance):
    choosing between equally good actions is not a disagreement."""
    model = mdp.model()
    outcomes_of = {s: dict(choices) for s, choices in model.items()}
    seen, todo = set(), [mdp.initial_state()]
    while todo:                                   # every state pi* can reach, any outcome
        s = todo.pop()
        if s in seen or mdp.is_terminal(s):
            continue
        seen.add(s)
        todo.extend(s2 for _, s2, _ in outcomes_of[s][reference[s]])
    same = compared = 0
    for s in seen:
        qs = sorted((q_value(mdp, outs, V_ref) for outs in outcomes_of[s].values()), reverse=True)
        if len(qs) > 1 and qs[0] - qs[1] <= tie_tolerance:
            continue                              # a tie: either action is optimal
        compared += 1
        same += policy[s] == reference[s]
    return same, compared
