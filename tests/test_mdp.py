"""Tests for the MDP lens (problems/mdp).

Run from the repository root:  python -m pytest
The required one: value iteration and policy iteration agree.
"""
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import rules
from player import PlayerState
from problems.mdp import (
    DEAD, GOAL, LOSE_TURN, MDP, MDPState, evaluate_policy, load_mdp,
    policy_iteration, simulate_plan, simulate_policy, search_plan, value_iteration,
)
from problems.mdp.simulate import sample
from problems.mdp.solvers import q_value

ROOT = Path(__file__).parent.parent
TINY = str(Path(__file__).parent / "configs" / "mdp_tiny.json")
CONFIGS = [TINY, str(ROOT / "config.json"), str(ROOT / "config_complex.json")]
THETA = 1e-9


def deterministic(mdp: MDP) -> MDP:
    """The same MDP with every failure probability at 0 and no slippery cell."""
    grid = mdp.world.grid.copy()
    grid[(grid > 0) & (grid < 1)] = 1
    probs = {k: 0.0 for k in mdp.world.probs if not k.startswith("_")}
    probs["low_stamina_threshold"] = mdp.world.probs["low_stamina_threshold"]
    world = replace(mdp.world, grid=grid, probs=probs)
    return MDP(world, mdp.runner, mdp.goal,
               {"goal_reward": mdp.goal_reward, "death_reward": mdp.death_reward,
                "living_reward": mdp.living_reward}, mdp.gamma)


# =============================================================================
# The model
# =============================================================================
@pytest.mark.parametrize("path", CONFIGS)
def test_transition_probabilities_sum_to_one(path):
    mdp = load_mdp(path)
    for s, choices in mdp.model().items():
        for a, outcomes in choices:
            assert all(0 <= p <= 1 for p, _, _ in outcomes)
            assert sum(p for p, _, _ in outcomes) == pytest.approx(1.0), (s, a)


@pytest.mark.parametrize("path", CONFIGS)
def test_state_space_within_bound(path):
    mdp = load_mdp(path)
    assert len(mdp.enumerate_states()) <= mdp.state_space_size()


def test_without_failures_the_mdp_is_the_deterministic_rules():
    """With every probability at 0, each action has one outcome: exactly rules.apply."""
    mdp = deterministic(load_mdp(TINY))
    for s, choices in mdp.model().items():
        for a, outcomes in choices:
            assert len(outcomes) == 1
            expected = mdp._settle(rules.apply(s.pstate, a, mdp.runner, mdp.world))
            assert outcomes[0][1] == expected


S, A, K = MDPState, rules.Action, rules.Kind
HAND_CHECKED = [
    # Jump over the pit: cost 2*2 + 0 = 4 -> stamina 0, end of turn +1 -> 1.
    # Fails with jump_fail_base 0.1; the only cell in between is the pit -> dead.
    (S((0, 1), 4), A(K.JUMP, (0, 3)), [(0.9, S((0, 3), 1)), (0.1, DEAD)]),
    # High wall at stamina 4 (> threshold 2): fails 0.05. Success pays 2 and chains;
    # failure stays, pays 2, the turn ends (+1).
    (S((1, 2), 4), A(K.HIGH_WALL, (1, 3)), [(0.95, S((1, 3), 2, 1)), (0.05, S((1, 2), 3))]),
    # Same after one obstacle this turn: + chain_penalty 0.1.
    (S((1, 2), 4, 1), A(K.HIGH_WALL, (1, 3)), [(0.85, S((1, 3), 2, 2)), (0.15, S((1, 2), 3))]),
    # Stamina 2 <= threshold: fails 0.2.
    (S((1, 2), 2), A(K.HIGH_WALL, (1, 3)), [(0.8, S((1, 3), 0, 1)), (0.2, S((1, 2), 1))]),
    # Walk onto the slippery cell (p = 0.5): lands either way; half the time loses next turn.
    (S((0, 1), 2), A(K.WALK, (1, 1)), [(0.5, S((1, 1), 3)), (0.5, S((1, 1), 3, 0, True))]),
    # The lost turn: only the end-of-turn +1.
    (S((1, 1), 3, 0, True), LOSE_TURN, [(1.0, S((1, 1), 4))]),
    # Low wall: cost 1, fails 0.05 (stays, turn ends +1).
    (S((2, 0), 1), A(K.LOW_WALL, (2, 1)), [(0.95, S((2, 1), 0, 1)), (0.05, S((2, 0), 1))]),
    # Ending a chain on the goal cell reaches the goal.
    (S((2, 3), 0, 1), A(K.END_TURN), [(1.0, GOAL)]),
    # Rest: +2, capped at max_stamina 4.
    (S((0, 0), 3), A(K.REST), [(1.0, S((0, 0), 4))]),
]


@pytest.mark.parametrize("state, action, expected", HAND_CHECKED)
def test_transitions_match_hand_computation(state, action, expected):
    mdp = load_mdp(TINY)
    assert action in mdp.actions(state)
    got = sorted(((round(p, 10), s2) for p, s2 in mdp.transitions(state, action)), key=str)
    assert got == sorted(((round(p, 10), s2) for p, s2 in expected), key=str)


def test_failed_long_jump_lands_nearer_the_end():
    """config.json: jump (0,0) h3 -> (3,0) h2, distance 3, cost 2*3 - 1 = 5 -> 0, +1 -> 1.
    Fails with 0.1 + 0.05 * (3 - 2) = 0.15, split 1 : 2 over the cells (1,0) and (2,0)."""
    mdp = load_mdp(str(ROOT / "config.json"))
    outcomes = mdp.transitions(S((0, 0), 5), A(K.JUMP, (3, 0)))
    got = sorted(((round(p, 10), s2) for p, s2 in outcomes), key=str)
    assert got == sorted([(0.85, S((3, 0), 1)), (0.05, S((1, 0), 1)), (0.1, S((2, 0), 1))], key=str)


def test_rewards():
    mdp = load_mdp(TINY)
    assert mdp.reward(S((2, 2), 0), A(K.WALK, (2, 3)), GOAL) == mdp.living_reward + mdp.goal_reward
    assert mdp.reward(S((0, 1), 4), A(K.JUMP, (0, 3)), DEAD) == mdp.living_reward + mdp.death_reward
    assert mdp.reward(S((1, 2), 4), A(K.HIGH_WALL, (1, 3)), S((1, 3), 2, 1)) == 0   # chain goes on
    assert mdp.reward(S((1, 2), 4), A(K.HIGH_WALL, (1, 3)), S((1, 2), 3)) == mdp.living_reward


@pytest.mark.parametrize("path", CONFIGS)
def test_every_state_is_valid(path):
    mdp = load_mdp(path)
    for s, choices in mdp.model().items():
        if mdp.is_terminal(s):
            continue
        assert 0 <= s.stamina <= mdp.runner.max_stamina
        assert s.chain <= mdp.runner.max_stamina
        assert not rules.is_pit(mdp.world, s.pos)
        assert not (s.skip and s.chain)
        assert choices, f"{s} has no action"


def test_failed_jump_over_a_pit_kills():
    """Jump (0,1) -> (0,3) over the pit (0,2): d = 2, fails with jump_fail_base, and the only
    cell along the jump is the pit, so every failure is a death."""
    mdp = load_mdp(TINY)
    s = MDPState((0, 1), 4)
    jump = rules.Action(rules.Kind.JUMP, (0, 3))
    assert jump in mdp.actions(s)
    dead = sum(p for p, s2 in mdp.transitions(s, jump) if s2 == DEAD)
    assert dead == pytest.approx(mdp.world.probs["jump_fail_base"])


def test_slip_loses_the_next_turn():
    """Walking onto the slippery cell (1,1) with p = 0.5: half the time the runner slips,
    lands there anyway, and the next state only allows LOSE_TURN."""
    mdp = load_mdp(TINY)
    s = MDPState((0, 1), 2)
    outcomes = mdp.transitions(s, rules.Action(rules.Kind.WALK, (1, 1)))
    slipped = [(p, s2) for p, s2 in outcomes if s2.skip]
    assert len(slipped) == 1 and slipped[0][0] == pytest.approx(0.5)
    s2 = slipped[0][1]
    assert s2.pos == (1, 1) and s2.chain == 0
    assert mdp.actions(s2) == [LOSE_TURN]
    [(p, after)] = mdp.transitions(s2, LOSE_TURN)
    assert not after.skip and after.stamina == min(s2.stamina + 1, mdp.runner.max_stamina)


def test_chain_penalty_and_low_stamina_wall():
    mdp = load_mdp(TINY)
    p = mdp.world.probs
    wall = rules.Action(rules.Kind.HIGH_WALL, (1, 3))
    assert mdp.fail_prob(MDPState((1, 2), 4), wall) == pytest.approx(p["high_wall_fail"])
    low = p["low_stamina_threshold"]
    assert mdp.fail_prob(MDPState((1, 2), low), wall) == pytest.approx(p["high_wall_fail_low_stamina"])
    assert mdp.fail_prob(MDPState((1, 2), 4, chain=2), wall) == \
        pytest.approx(p["high_wall_fail"] + 2 * p["chain_penalty"])


def test_goal_only_counts_outside_a_chain():
    mdp = load_mdp(TINY)
    assert mdp._settle(PlayerState(mdp.goal, 3, 0)) == GOAL
    assert mdp._settle(PlayerState(mdp.goal, 3, 1)) != GOAL


# =============================================================================
# Value iteration and policy iteration agree (required test)
# =============================================================================
@pytest.mark.parametrize("path", CONFIGS)
def test_value_and_policy_iteration_agree(path):
    mdp = load_mdp(path)
    vi = value_iteration(mdp, THETA, 10_000)
    pi = policy_iteration(mdp, THETA, 10_000)
    assert pi.history[-1] == 0                       # PI stopped because the policy is stable
    for s in vi.V:
        assert vi.V[s] == pytest.approx(pi.V[s], abs=1e-6)
    # The two policies may differ only between actions of equal value: both are optimal.
    v_of_vi_policy = evaluate_policy(mdp, vi.policy, {s: 0.0 for s in vi.V}, THETA, 10_000)
    for s in vi.V:
        assert v_of_vi_policy[s] == pytest.approx(pi.V[s], abs=1e-6)


def exact_value(mdp: MDP, policy: dict) -> dict:
    """V of a fixed policy, solved exactly as a linear system (I - gamma P) V = R."""
    model = mdp.model()
    index = {s: i for i, s in enumerate(model)}
    P = np.eye(len(model))
    R = np.zeros(len(model))
    for s, choices in model.items():
        if s in policy:
            for p, s2, r in dict(choices)[policy[s]]:
                P[index[s], index[s2]] -= mdp.gamma * p
                R[index[s]] += p * r
    V = np.linalg.solve(P, R)
    return {s: V[i] for s, i in index.items()}


@pytest.mark.parametrize("path", CONFIGS)
def test_value_iteration_satisfies_bellman_and_matches_exact_solve(path):
    """An independent check: V from VI is a fixed point of the Bellman optimality equation,
    and equals the exact (linear-algebra) value of its own greedy policy."""
    mdp = load_mdp(path)
    vi = value_iteration(mdp, THETA, 10_000)
    exact = exact_value(mdp, vi.policy)
    for s, choices in mdp.model().items():
        best = max((q_value(mdp, out, vi.V) for _, out in choices), default=0.0)
        assert vi.V[s] == pytest.approx(best, abs=1e-6)
        assert vi.V[s] == pytest.approx(exact[s], abs=1e-6)


@pytest.mark.parametrize("gamma", [0.5, 0.95, 0.99])
def test_value_and_policy_iteration_agree_for_other_gammas(gamma):
    mdp = load_mdp(str(ROOT / "config_complex.json"), gamma=gamma)
    vi = value_iteration(mdp, THETA, 100_000)
    pi = policy_iteration(mdp, THETA, 10_000)
    assert max(abs(vi.V[s] - pi.V[s]) for s in vi.V) < 1e-5


def test_monte_carlo_return_matches_v_start():
    """Sampled discounted returns of the VI policy average to V(start) (within 4 standard
    errors), so the sampled world and the model the solvers use are the same."""
    mdp = load_mdp(str(ROOT / "config_complex.json"))
    vi = value_iteration(mdp, THETA, 10_000)
    start, rng, returns = mdp.initial_state(), random.Random(0), []
    for _ in range(5000):
        s, ret, discount = start, 0.0, 1.0
        while not mdp.is_terminal(s):
            a = vi.policy[s]
            s2 = sample(mdp.transitions(s, a), rng)
            ret += discount * mdp.reward(s, a, s2)
            discount *= mdp.gamma
            s = s2
        returns.append(ret)
    mean, sd = np.mean(returns), np.std(returns, ddof=1)
    assert abs(mean - vi.V[start]) < 4 * sd / np.sqrt(len(returns))


def test_value_iteration_converges():
    vi = value_iteration(load_mdp(TINY), 1e-6, 10_000)
    assert vi.history[-1] < 1e-6
    assert vi.iterations < 10_000


# =============================================================================
# Simulation
# =============================================================================
def test_same_seed_same_episode():
    mdp = load_mdp(str(ROOT / "config.json"))
    policy = value_iteration(mdp, 1e-6, 1000).policy
    a = simulate_policy(mdp, policy, seed=3, max_steps=50)
    b = simulate_policy(mdp, policy, seed=3, max_steps=50)
    assert a.states == b.states and a.actions == b.actions


def test_search_plan_reaches_goal_in_a_deterministic_world():
    mdp = deterministic(load_mdp(str(ROOT / "config.json")))
    plan = search_plan(mdp)
    assert plan
    ep = simulate_plan(mdp, plan, seed=0, max_steps=100)
    assert ep.outcome == "goal"
    assert ep.turns == sum(a.ends_turn for a in plan)   # the search path cost
