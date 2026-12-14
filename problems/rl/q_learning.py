"""Tabular Q-learning with an epsilon-greedy behaviour policy.

The agent only uses the environment's reset(), step(), actions() and gamma: it never sees the
transition probabilities or the rewards in advance, only the samples step() returns.

Update, after each step (s, a) -> (r, s'):
    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))
with the max term = 0 when s' is terminal (GOAL or DEAD).

- Step size: "constant" uses alpha for every update; "visits" uses 1 / N(s, a), N = how many
  times the pair was updated, so Q(s, a) is the plain average of its targets (this decreasing
  step meets the Robbins-Monro conditions). A constant alpha keeps over-reacting to rare bad
  outcomes: one death drops a risky action's value, the greedy policy then stops trying it, and
  the estimate stays too low (see the RL experiment).
  "rescaled" uses 1 / (1 + (1 - gamma) * N(s, a)) (also Robbins-Monro). With 1/N the early
  targets, computed while every Q was still wrong, are averaged in forever: the error shrinks only
  like N^-(1 - gamma), N^-0.1 for gamma 0.9. Dividing N by 1/(1 - gamma), the horizon, forgets
  them faster; the step comes from gamma, so there is no extra number to tune.
- Q of a pair never tried is q_init (config). It is a neutral start, not "optimistic": near the
  goal the true values are positive, so 0 is below them there. Exploration comes from epsilon.
- Epsilon decays linearly from epsilon_start to epsilon_end over epsilon_decay_episodes episodes,
  then stays at epsilon_end.
- Hitting max_steps is a time limit, not a terminal state: the last update still uses
  max Q(s', .), because the state has no clock and s' is a normal state.
- Convergence: an epsilon floor never reaches 0 (not GLIE), and a constant alpha is not
  Robbins-Monro, so Q is not guaranteed to converge exactly. That is why we judge the greedy
  POLICY (evaluated exactly, see evaluate.py), not the Q values.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from problems.mdp import DEAD, GOAL


@dataclass
class QResult:
    Q: dict                                       # (state, action) -> value, only pairs seen
    q_init: float                                 # value of a pair never updated
    returns: list = field(default_factory=list)   # total (undiscounted) reward of each episode
    outcomes: list = field(default_factory=list)  # goal | dead | max_steps, per episode
    steps: list = field(default_factory=list)     # actions taken in each episode
    visits: dict = field(default_factory=dict)    # (state, action) -> number of updates

    @property
    def env_steps(self) -> int:
        """Samples the agent drew from the environment: the price of not knowing the model."""
        return sum(self.steps)


def q_of(Q: dict, q_init: float, state, action) -> float:
    return Q.get((state, action), q_init)


def best_action(Q: dict, q_init: float, state, actions: list):
    """argmax_a Q(s, a). Ties go to the first action in rules order (max keeps the first),
    the same rule as value iteration's extract_policy, so the two can be compared."""
    return max(actions, key=lambda a: q_of(Q, q_init, state, a))


def epsilon_greedy(Q: dict, q_init: float, state, actions: list, epsilon: float,
                   rng: random.Random):
    """A random legal action with probability epsilon, else the best one by Q."""
    if rng.random() < epsilon:
        return rng.choice(actions)
    return best_action(Q, q_init, state, actions)


def epsilon_at(episode: int, epsilon_start: float, epsilon_end: float, decay_episodes: int) -> float:
    """epsilon_start at episode 0, down to epsilon_end at episode decay_episodes, then flat."""
    if decay_episodes < 1:
        raise ValueError("epsilon_decay_episodes must be at least 1")
    t = min(episode / decay_episodes, 1.0)
    return epsilon_start + (epsilon_end - epsilon_start) * t


STEP_SIZES = ("constant", "visits", "rescaled")


def q_learning(env, episodes: int, alpha: float, epsilon_start: float, epsilon_end: float,
               epsilon_decay_episodes: int, max_steps: int, q_init: float, seed: int,
               on_episode=None, step_size: str = "constant") -> QResult:
    """Learn Q from `episodes` episodes of at most `max_steps` actions.
    `seed` drives the agent's own random choices (exploration); the world's randomness has its
    own seed inside env. on_episode(k, result), if given, is called after episode k; it must not
    use env (it would consume the world's random numbers and change the training)."""
    if epsilon_decay_episodes < 1:
        raise ValueError("epsilon_decay_episodes must be at least 1")
    if step_size not in STEP_SIZES:
        raise ValueError(f"step_size must be one of {STEP_SIZES}")
    rng = random.Random(seed)
    result = QResult({}, q_init)
    Q, N, gamma = result.Q, result.visits, env.gamma
    for k in range(episodes):
        epsilon = epsilon_at(k, epsilon_start, epsilon_end, epsilon_decay_episodes)
        s = env.reset()
        total, outcome, n = 0.0, "max_steps", 0
        while n < max_steps:
            a = epsilon_greedy(Q, q_init, s, env.actions(s), epsilon, rng)
            s2, r, done = env.step(a)
            n += 1
            if done:                       # GOAL or DEAD: nothing after it
                target = r
            else:                          # includes the last step of a time-limited episode
                target = r + gamma * max(q_of(Q, q_init, s2, b) for b in env.actions(s2))
            N[(s, a)] = N.get((s, a), 0) + 1
            if step_size == "constant":
                step = alpha
            elif step_size == "visits":
                step = 1 / N[(s, a)]
            else:                                           # "rescaled"
                step = 1 / (1 + (1 - gamma) * N[(s, a)])
            old = q_of(Q, q_init, s, a)
            Q[(s, a)] = old + step * (target - old)
            total += r
            s = s2
            if done:
                outcome = "goal" if s2 == GOAL else "dead" if s2 == DEAD else "terminal"
                break
        result.returns.append(total)
        result.outcomes.append(outcome)
        result.steps.append(n)
        if on_episode is not None:
            on_episode(k, result)
    return result


def train(env, rl: dict, seed: int, on_episode=None, episodes: int | None = None) -> QResult:
    """q_learning with the settings of a config's "rl" block (episodes can be overridden)."""
    return q_learning(env, episodes if episodes is not None else rl["episodes"], rl["alpha"],
                      rl["epsilon_start"], rl["epsilon_end"], rl["epsilon_decay_episodes"],
                      rl["max_steps"], rl["q_init"], seed, on_episode, rl["step_size"])


def greedy_policy(result: QResult, env, states) -> dict:
    """pi(s) = argmax_a Q(s, a) for every non-terminal state in `states` (unvisited states get
    the first legal action, by the tie rule)."""
    return {s: best_action(result.Q, result.q_init, s, env.actions(s))
            for s in states if env.actions(s)}


def values(result: QResult, env, states) -> dict:
    """V_Q(s) = max_a Q(s, a): the agent's own estimate of each state's value."""
    return {s: max(q_of(result.Q, result.q_init, s, a) for a in env.actions(s))
            for s in states if env.actions(s)}
