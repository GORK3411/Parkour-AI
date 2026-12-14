"""Tests for the RL lens (bonus): the environment, Q-learning and the exact grading.

Run from the repository root:  python -m pytest tests/test_rl.py
"""
import random
from collections import Counter
from pathlib import Path

import pytest

from problems.mdp import DEAD, GOAL, MDPState, load_mdp
from problems.rl import (
    NotConverged, agreement, check_settings, epsilon_at, evaluate_exactly, greedy_policy,
    load_env, load_rl_settings, optimal_policy, q_learning, regret, regret_bound, train,
)

ROOT = Path(__file__).parent.parent
TINY = str(Path(__file__).parent / "configs" / "mdp_tiny.json")
EXP_CONFIGS = ROOT / "experiments" / "configs"
CLIFF = str(EXP_CONFIGS / "mdp_cliff.json")
SLIPPERY = str(EXP_CONFIGS / "mdp_slippery.json")
RL = load_rl_settings(TINY)          # every number the tests use comes from here




class StubEnv:
    """Only the four members the agent may use: proves it never reads the model."""
    def __init__(self, env):
        self._reset, self._step, self.actions, self.gamma = env.reset, env.step, env.actions, env.gamma

    def reset(self):
        return self._reset()

    def step(self, action):
        return self._step(action)


# =============================================================================
# Environment
# =============================================================================
def test_reset_returns_the_start_state():
    env = load_env(TINY, 0)
    assert env.reset() == load_mdp(TINY).initial_state()


def test_step_refuses_misuse():
    env = load_env(TINY, 0)
    with pytest.raises(RuntimeError):                     # before reset
        env.step(load_mdp(TINY).actions(load_mdp(TINY).initial_state())[0])
    s = env.reset()
    illegal = next(a for a in load_mdp(CLIFF).actions(load_mdp(CLIFF).initial_state())
                   if a not in env.actions(s))
    with pytest.raises(ValueError):
        env.step(illegal)
    env.state = GOAL                                      # an ended episode
    with pytest.raises(RuntimeError):
        env.step(illegal)


def outcome_frequencies(path, state, dest):
    """Sampled vs exact next-state frequencies of one action, exact probabilities summed by
    next state (transitions() can list the same state, e.g. DEAD, several times)."""
    mdp, env = load_mdp(path), load_env(path, RL["world_seed"])
    action = next(a for a in mdp.actions(state) if a.dest == dest)
    exact = Counter()
    for p, s2 in mdp.transitions(state, action):
        exact[s2] += p
    seen = Counter()
    for _ in range(RL["freq_samples"]):
        env.state = state
        seen[env.step(action)[0]] += 1
    return exact, {s2: n / RL["freq_samples"] for s2, n in seen.items()}


@pytest.mark.parametrize("path, pos, dest", [
    (CLIFF, (3, 1), (3, 3)),          # jump over a pit: lands or dies
    (CLIFF, (0, 6), (2, 8)),          # diagonal jump over the pit band
    (SLIPPERY, (2, 0), (2, 2)),       # jump onto a slippery cell: slip or not
])
def test_step_samples_from_the_mdp_transitions(path, pos, dest):
    state = MDPState(pos, load_mdp(path).runner.max_stamina)
    exact, seen = outcome_frequencies(path, state, dest)
    assert len(exact) > 1                                  # a real random choice
    assert set(seen) <= set(exact)
    for s2, p in exact.items():
        assert seen.get(s2, 0.0) == pytest.approx(p, abs=RL["freq_tolerance"])


# =============================================================================
# Q-learning
# =============================================================================
def test_epsilon_schedule():
    assert epsilon_at(0, 1.0, 0.1, 10) == 1.0
    assert epsilon_at(5, 1.0, 0.1, 10) == pytest.approx(0.55)
    assert epsilon_at(10, 1.0, 0.1, 10) == pytest.approx(0.1)
    assert epsilon_at(99, 1.0, 0.1, 10) == pytest.approx(0.1)    # flat after the decay
    with pytest.raises(ValueError):
        epsilon_at(0, 1.0, 0.1, 0)


class ScriptedEnv:
    """A 2-step world with known rewards, to check the update rule by hand."""
    gamma = 0.5

    def __init__(self, terminal_second: bool):
        self.terminal_second = terminal_second

    def reset(self):
        self.t = 0
        return "s0"

    def actions(self, s):
        return [] if s == GOAL else ["a"]

    def step(self, a):
        self.t += 1
        if self.t == 1:
            return "s1", -1.0, False
        return (GOAL, 10.0, True) if self.terminal_second else ("s2", -1.0, False)


def test_q_update_by_hand():
    """alpha 0.5, gamma 0.5, q_init 0. Episode: s0 -(-1)-> s1 -(+10)-> GOAL.
    Q(s0,a) = 0 + 0.5 * (-1 + 0.5 * 0 - 0) = -0.5
    Q(s1,a) = 0 + 0.5 * (10 - 0) = 5            (terminal: no bootstrap)"""
    res = q_learning(ScriptedEnv(True), 1, 0.5, 0.0, 0.0, 1, 10, 0.0, 0)
    assert res.Q[("s0", "a")] == pytest.approx(-0.5)
    assert res.Q[("s1", "a")] == pytest.approx(5.0)
    assert res.outcomes == ["goal"]


def test_time_limit_still_bootstraps():
    """max_steps 2 with q_init 4 and no terminal: the last update uses max Q(s2, .) = 4.
    Q(s1,a) = 4 + 0.5 * (-1 + 0.5 * 4 - 4) = 2.5 (a terminal target would give 1.5)."""
    res = q_learning(ScriptedEnv(False), 1, 0.5, 0.0, 0.0, 1, 2, 4.0, 0)
    assert res.Q[("s1", "a")] == pytest.approx(2.5)
    assert res.outcomes == ["max_steps"]


def test_q_learning_is_reproducible_with_a_seed():
    a = train(load_env(TINY, RL["world_seed"]), RL, 0, episodes=200)
    b = train(load_env(TINY, RL["world_seed"]), RL, 0, episodes=200)
    c = train(load_env(TINY, RL["world_seed"]), RL, 1, episodes=200)
    assert a.Q == b.Q and a.returns == b.returns
    assert a.Q != c.Q


def test_evaluation_callback_does_not_change_training():
    mdp = load_mdp(TINY)
    ref = optimal_policy(mdp, RL["theta_vi"], RL["eval_max_iter"])
    states = list(mdp.model())

    def grade(k, res):
        regret(mdp, greedy_policy(res, env_b, states), ref, RL)

    env_a, env_b = load_env(TINY, RL["world_seed"]), load_env(TINY, RL["world_seed"])
    assert train(env_a, RL, 0, episodes=200).Q == train(env_b, RL, 0, grade, episodes=200).Q


def test_agent_only_uses_reset_step_actions_gamma():
    env = load_env(TINY, RL["world_seed"])
    plain = train(load_env(TINY, RL["world_seed"]), RL, 0, episodes=100)
    assert train(StubEnv(env), RL, 0, episodes=100).Q == plain.Q


# =============================================================================
# Grading against value iteration
# =============================================================================
def test_pi_star_has_zero_regret():
    mdp = load_mdp(CLIFF)
    ref = optimal_policy(mdp, RL["theta_vi"], RL["eval_max_iter"])
    assert regret(mdp, ref, ref, RL)[2] == 0.0


def test_unconverged_evaluation_raises():
    mdp = load_mdp(CLIFF)
    ref = optimal_policy(mdp, RL["theta_vi"], RL["eval_max_iter"])
    with pytest.raises(NotConverged):
        evaluate_exactly(mdp, ref, RL["theta_eval"], 3)


def test_settings_are_checked():
    mdp = load_mdp(TINY)
    check_settings(mdp, RL)
    with pytest.raises(ValueError):
        check_settings(mdp, {**RL, "regret_tolerance": regret_bound(0.9, RL["theta_eval"], RL["theta_vi"]) / 2})
    with pytest.raises(ValueError):
        check_settings(load_mdp(TINY, gamma=1.0), RL)


def test_q_learning_policy_matches_value_iteration_on_a_tiny_map():
    """Deterministic world (noise 0): the greedy policy is optimal (regret 0), on every seed."""
    mdp = load_mdp(TINY, noise=0)
    ref = optimal_policy(mdp, RL["theta_vi"], RL["eval_max_iter"])
    V_ref = evaluate_exactly(mdp, ref, RL["theta_eval"], RL["eval_max_iter"])
    for seed in RL["agent_seeds"]:
        env = load_env(TINY, RL["world_seed"], noise=0)
        policy = greedy_policy(train(env, RL, seed), env, list(mdp.model()))
        assert regret(mdp, policy, ref, RL)[2] == 0.0
        same, compared = agreement(mdp, policy, ref, V_ref, RL["tie_tolerance"])
        assert compared > 0 and same == compared


def test_visit_step_size_averages_the_targets():
    """step_size "visits": Q(s, a) is the plain mean of its targets. ScriptedEnv run twice with the
    same targets -1 (s0) and 10 (s1): after 2 episodes Q = mean = the target itself."""
    res = q_learning(ScriptedEnv(True), 2, 0.5, 0.0, 0.0, 1, 10, 0.0, 0, step_size="visits")
    assert res.visits[("s1", "a")] == 2
    assert res.Q[("s1", "a")] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        q_learning(ScriptedEnv(True), 1, 0.5, 0.0, 0.0, 1, 10, 0.0, 0, step_size="other")


def test_experiment_script_runs(tmp_path):
    """Smoke test with very few episodes: every file is written and every curve has >= 2 points."""
    import importlib.util
    import pandas as pd
    spec = importlib.util.spec_from_file_location("experiment_rl", ROOT / "experiments" / "experiment_rl.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(["--out", str(tmp_path), "--episodes", "20"])
    for name in ["rl_settings", "rl_vs_vi", "rl_living_reward_flip"]:
        assert (tmp_path / f"{name}.csv").exists() and (tmp_path / f"{name}.md").exists()
    for name in ["rl_learning_curve", "rl_vs_vi", "rl_routes_cliff", "rl_routes_slippery"]:
        assert (tmp_path / f"{name}.png").exists()
    curve = pd.read_csv(tmp_path / "rl_learning_curve.csv")
    assert curve.groupby(["map", "step_size", "agent_seed"]).size().min() >= 2


def test_rescaled_step_size():
    """step_size "rescaled": step = 1 / (1 + (1 - gamma) N). ScriptedEnv(True) has gamma 0.5 and
    target 10 at s1: Q = 0 + 1/1.5 * 10 after one update, then + 1/2 * (10 - Q) after the second."""
    res = q_learning(ScriptedEnv(True), 1, 0.5, 0.0, 0.0, 1, 10, 0.0, 0, step_size="rescaled")
    assert res.Q[("s1", "a")] == pytest.approx(10 / 1.5)
    res = q_learning(ScriptedEnv(True), 2, 0.5, 0.0, 0.0, 1, 10, 0.0, 0, step_size="rescaled")
    first = 10 / 1.5
    assert res.Q[("s1", "a")] == pytest.approx(first + (10 - first) / 2)
