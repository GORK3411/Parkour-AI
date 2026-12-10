"""Value iteration and policy iteration, written from scratch on the table mdp.model().

Both return a SolveResult with V, the policy and the convergence history, so the
experiments script can plot convergence and the demo can show the iterations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from problems.mdp.mdp_problem import MDP


@dataclass
class SolveResult:
    V: dict                  # state -> value
    policy: dict             # non-terminal state -> best action
    iterations: int          # VI: sweeps; PI: improvement steps
    history: list            # VI: max |V change| per sweep; PI: actions changed per step
    v_start: list            # V(start) after each iteration (convergence plot)
    snapshots: list = field(default_factory=list)  # [(iteration, V, policy)] for the demo


def q_value(mdp: MDP, outcomes: list, V: dict) -> float:
    """Q(s, a) = sum over outcomes of p * (r + gamma * V(s'))."""
    return sum(p * (r + mdp.gamma * V[s2]) for p, s2, r in outcomes)


def extract_policy(mdp: MDP, V: dict) -> dict:
    """pi(s) = argmax_a Q(s, a). Ties go to the first action in legal_actions order,
    so the policy is the same on every run."""
    policy = {}
    for s, choices in mdp.model().items():
        best_a, best_q = None, None
        for a, outcomes in choices:
            q = q_value(mdp, outcomes, V)
            if best_q is None or q > best_q:
                best_a, best_q = a, q
        if best_a is not None:          # GOAL and DEAD have no action
            policy[s] = best_a
    return policy


def value_iteration(mdp: MDP, theta: float, max_iter: int, keep_every: int = 0) -> SolveResult:
    """V_{k+1}(s) = max_a Q_k(s, a), all states at once, until max |V_{k+1} - V_k| < theta.
    On stopping, V is within theta * gamma / (1 - gamma) of the true V* (e.g. 9 * theta for
    gamma = 0.9), so use a smaller theta when comparing values closely.
    keep_every > 0 keeps a snapshot every k sweeps (and the last one) for the demo."""
    model = mdp.model()
    start = mdp.initial_state()
    V = {s: 0.0 for s in model}         # terminals stay at 0
    history, v_start, snapshots = [], [], []
    if keep_every:
        snapshots.append((0, V, extract_policy(mdp, V)))

    k = 0
    for k in range(1, max_iter + 1):
        new_V = {s: max((q_value(mdp, out, V) for _, out in choices), default=0.0)
                 for s, choices in model.items()}
        delta = max(abs(new_V[s] - V[s]) for s in model)
        V = new_V
        history.append(delta)
        v_start.append(V[start])
        if keep_every and k % keep_every == 0:
            snapshots.append((k, V, extract_policy(mdp, V)))
        if delta < theta:
            break

    policy = extract_policy(mdp, V)
    if keep_every and snapshots[-1][0] != k:
        snapshots.append((k, V, policy))
    return SolveResult(V, policy, k, history, v_start, snapshots)


def evaluate_policy(mdp: MDP, policy: dict, V: dict, theta: float, max_iter: int) -> dict:
    """Iterative policy evaluation: V(s) = Q(s, pi(s)) repeated until the change < theta.
    Starts from the given V (warm start from the previous policy's values)."""
    model = mdp.model()
    outcomes_of = {s: dict(choices) for s, choices in model.items()}   # s -> {a: outcomes}
    for _ in range(max_iter):
        new_V = {s: (q_value(mdp, outcomes_of[s][policy[s]], V) if s in policy else 0.0)
                 for s in model}
        delta = max(abs(new_V[s] - V[s]) for s in model)
        V = new_V
        if delta < theta:
            break
    return V


def policy_iteration(mdp: MDP, theta: float, max_iter: int, keep_every: int = 0) -> SolveResult:
    """Start from the first legal action everywhere; repeat
         1. evaluate the policy,
         2. improve it greedily (switch only if strictly better, so it cannot cycle on ties),
    until no action changes. keep_every > 0 keeps a snapshot of every step for the demo."""
    model = mdp.model()
    start = mdp.initial_state()
    policy = {s: choices[0][0] for s, choices in model.items() if choices}
    V = {s: 0.0 for s in model}
    history, v_start, snapshots = [], [], []

    k = 0
    for k in range(1, max_iter + 1):
        V = evaluate_policy(mdp, policy, V, theta, max_iter)
        changed = 0
        for s, choices in model.items():
            if not choices:
                continue
            outcomes_of = dict(choices)
            best_a = policy[s]
            best_q = q_value(mdp, outcomes_of[best_a], V)
            for a, outcomes in choices:
                q = q_value(mdp, outcomes, V)
                if q > best_q + theta:          # strictly better (beyond evaluation noise)
                    best_a, best_q = a, q
            if best_a != policy[s]:
                policy[s] = best_a
                changed += 1
        history.append(changed)
        v_start.append(V[start])
        if keep_every:
            snapshots.append((k, V, dict(policy)))
        if changed == 0:
            break
    return SolveResult(V, policy, k, history, v_start, snapshots)
