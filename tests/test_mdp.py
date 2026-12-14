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
    compare_plan_and_policy, policy_iteration, simulate_plan, simulate_policy,
    simulate_replanning, search_plan, value_iteration,
)
from problems.mdp.simulate import sample
from problems.mdp.solvers import q_value

ROOT = Path(__file__).parent.parent
EXP_CONFIGS = ROOT / "experiments" / "configs"   # experiment and demo maps, also tested here
TINY = str(Path(__file__).parent / "configs" / "mdp_tiny.json")
CONFIGS = [TINY, str(EXP_CONFIGS / "config.json"), str(EXP_CONFIGS / "config_complex.json")]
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
    mdp = load_mdp(str(EXP_CONFIGS / "config.json"))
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
    mdp = load_mdp(str(EXP_CONFIGS / "config_complex.json"), gamma=gamma)
    vi = value_iteration(mdp, THETA, 100_000)
    pi = policy_iteration(mdp, THETA, 10_000)
    assert max(abs(vi.V[s] - pi.V[s]) for s in vi.V) < 1e-5


def test_monte_carlo_return_matches_v_start():
    """Sampled discounted returns of the VI policy average to V(start) (within 4 standard
    errors), so the sampled world and the model the solvers use are the same."""
    mdp = load_mdp(str(EXP_CONFIGS / "config_complex.json"))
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
    mdp = load_mdp(str(EXP_CONFIGS / "config.json"))
    policy = value_iteration(mdp, 1e-6, 1000).policy
    a = simulate_policy(mdp, policy, seed=3, max_steps=50)
    b = simulate_policy(mdp, policy, seed=3, max_steps=50)
    assert a.states == b.states and a.actions == b.actions


def test_search_plan_reaches_goal_in_a_deterministic_world():
    mdp = deterministic(load_mdp(str(EXP_CONFIGS / "config.json")))
    plan = search_plan(mdp)
    assert plan
    ep = simulate_plan(mdp, plan, seed=0, max_steps=100)
    assert ep.outcome == "goal"
    assert ep.turns == sum(a.ends_turn for a in plan)   # the search path cost


# =============================================================================
# Noise, flag overrides, replanning, the experiment maps
# =============================================================================
CLIFF = str(EXP_CONFIGS / "mdp_cliff.json")
SLIPPERY = str(EXP_CONFIGS / "mdp_slippery.json")


@pytest.mark.parametrize("path", [TINY, CLIFF, SLIPPERY])
def test_noise_zero_is_the_deterministic_world(path):
    """noise 0: every action has exactly one outcome, the one rules.apply gives."""
    mdp = load_mdp(path, noise=0)
    for s, choices in mdp.model().items():
        for a, outcomes in choices:
            assert len(outcomes) == 1 and outcomes[0][0] == pytest.approx(1.0)
            assert outcomes[0][1] == mdp.intended(s, a)


def test_noise_scales_failure_probabilities():
    """The first deadly jump of the cliff map fails with 0.1 x noise."""
    for noise, fail in [(0.5, 0.05), (1, 0.1), (2, 0.2)]:
        mdp = load_mdp(CLIFF, noise=noise)
        s = MDPState((3, 1), 5)
        a = next(a for a in mdp.actions(s) if a.dest == (3, 3))
        assert dict((s2, p) for p, s2 in mdp.transitions(s, a))[DEAD] == pytest.approx(fail)


def test_load_mdp_overrides_only_the_given_values():
    base = load_mdp(CLIFF)
    mdp = load_mdp(CLIFF, gamma=0.5, living_reward=-3, noise=2)
    assert (mdp.gamma, mdp.living_reward, mdp.noise) == (0.5, -3, 2)
    assert (mdp.goal_reward, mdp.death_reward) == (base.goal_reward, base.death_reward)


def test_replanning_recovers_where_the_blind_plan_gets_stuck():
    """Slippery map: failures never kill, so replanning always reaches the goal,
    while the blind plan sometimes breaks (stuck)."""
    mdp = load_mdp(SLIPPERY)
    policy = value_iteration(mdp, THETA, 10_000).policy
    r = compare_plan_and_policy(mdp, search_plan(mdp), policy, 200, 0, 200)
    assert r["replan"]["goal"] == 1.0 and r["policy"]["goal"] == 1.0
    assert r["plan"]["stuck"] > 0 and r["replan"]["mean_replans"] > 0


def test_replanning_equals_the_plan_when_nothing_fails():
    mdp = load_mdp(CLIFF, noise=0)
    plan, replan = simulate_plan(mdp, search_plan(mdp), 0, 200), simulate_replanning(mdp, 0, 200)
    assert plan.actions == replan.actions and replan.replans == 0 and replan.outcome == GOAL.lower()


def test_cliff_policy_changes_with_living_reward():
    """The sweep's key behaviour: a costly turn makes the policy take the short, deadly row."""
    def first_move(**kw):
        mdp = load_mdp(CLIFF, **kw)
        return value_iteration(mdp, THETA, 10_000).policy[mdp.initial_state()].dest
    assert first_move() == (1, 0)                    # normal: up, toward the safe top row
    assert first_move(living_reward=-3) == (3, 1)    # costly turns: along the bottom row


def test_experiment_script_runs(tmp_path):
    """Smoke test with very few episodes: every table and figure is written."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("experiment_mdp", ROOT / "experiments" / "experiment_mdp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(["--out", str(tmp_path), "--episodes", "3"])
    for name in ["mdp_model", "mdp_transition_example", "mdp_solvers", "mdp_sweep",
                 "mdp_sweep_curves", "mdp_plan_vs_policy", "mdp_recap"]:
        assert (tmp_path / f"{name}.csv").exists() and (tmp_path / f"{name}.md").exists()
    for name in ["mdp_convergence", "mdp_policy_cliff", "mdp_policy_slippery",
                 "mdp_sweep_routes", "mdp_sweep_curves", "mdp_plan_vs_policy", "mdp_recap_routes"]:
        assert (tmp_path / f"{name}.png").exists()


def test_demo_precomputes_one_run_per_living_reward():
    """demo.py --living-rewards: one run per value, starting on the config's own value."""
    import demo
    params = vars(demo.build_parser().parse_args(
        ["mdp", "--config", CLIFF, "--living-rewards", "-3", "-1", "-0.2"]))
    data = demo.run_mdp_variants(params)
    assert [v["value"] for v in data["variants"]] == [-3, -1, -0.2]
    assert [v["stats"]["living_reward"] for v in data["variants"]] == [-3, -1, -0.2]
    assert data["variant"] == 1                       # mdp_cliff.json has living_reward -1
    # a single value (--living-reward) gives a single run, no selector
    single = demo.run_mdp_variants({**params, "living_rewards": None, "living_reward": -2.0})
    assert "variants" not in single and single["stats"]["living_reward"] == -2.0


# =============================================================================
# Demo maps for the parameter recap (mdp_living_noise.json, mdp_gamma.json)
# =============================================================================
LIVING_NOISE = str(EXP_CONFIGS / "mdp_living_noise.json")
GAMMA_MAP = str(EXP_CONFIGS / "mdp_gamma.json")
DEATH_JUMP = rules.Action(rules.Kind.JUMP, (8, 14))     # the 12-cell jump over the chasm


def behaviour(path, horizon=300, **kw):
    """Solve, then follow the policy EXACTLY (the full distribution, no sampling) for `horizon`
    turns. Returns (kind, P(goal), P(death)) with kind one of:
    'stays'  never reaches the goal and never dies   'safe'  reaches the goal, never dies
    'risky'  some deaths, but under half             'death' dies more often than not."""
    mdp = load_mdp(path, **kw)
    policy = value_iteration(mdp, THETA, 100_000).policy
    dist, p_goal, p_dead = {mdp.initial_state(): 1.0}, 0.0, 0.0
    for _ in range(horizon):
        nxt = {}
        for s, p in dist.items():
            for q, s2 in mdp.transitions(s, policy[s]):
                if s2 == GOAL:
                    p_goal += p * q
                elif s2 == DEAD:
                    p_dead += p * q
                else:
                    nxt[s2] = nxt.get(s2, 0.0) + p * q
        dist = nxt
    if p_goal + p_dead < 0.01:
        kind = "stays"
    elif p_dead < 0.005:
        kind = "safe"
    else:
        kind = "risky" if p_dead < 0.5 else "death"
    return kind, p_goal, p_dead


def takes_death_jump(path, **kw):
    mdp = load_mdp(path, **kw)
    policy = value_iteration(mdp, THETA, 100_000).policy
    s = mdp.initial_state()
    for _ in range(5):                       # the jump comes after 2 walks
        if policy[s] == DEATH_JUMP:
            return True
        s = mdp.intended(s, policy[s])
    return False


@pytest.mark.parametrize("living_reward, expected", [
    (2, "stays"),      # very high: stays alive to keep collecting reward
    (-0.2, "safe"),    # about 0: the long safe zigzag
    (-1, "risky"),     # moderately negative: the stepping-stone lane
    (-5, "death"),     # very negative: the 60% death jump
])
def test_living_reward_rows(living_reward, expected):
    assert behaviour(LIVING_NOISE, living_reward=living_reward)[0] == expected
    assert takes_death_jump(LIVING_NOISE, living_reward=living_reward) == (expected == "death")


@pytest.mark.parametrize("noise, living_reward, expected", [
    (0, -1, "safe"),      # very low: nothing fails, so the shortest route (the jump) is safe
    (0.5, -1, "risky"),   # low: the risky jump is worth it
    (2, -1, "safe"),      # high: avoids every deadly jump
    (10, -1, "stays"),    # very high: every jump and the bars always fail, the goal is out of reach
    (10, -3, "death"),    # ... and with a very negative living reward, dying beats waiting
])
def test_noise_rows(noise, living_reward, expected):
    assert behaviour(LIVING_NOISE, noise=noise, living_reward=living_reward)[0] == expected
    if noise < 1:
        assert takes_death_jump(LIVING_NOISE, noise=noise, living_reward=living_reward)


@pytest.mark.parametrize("gamma, living_reward, expected", [
    (0.5, -1, "risky"),    # low: impatient, the short jump onto the goal
    (0.99, -1, "safe"),    # high: patient, the safe detour
    (0.5, 0, "risky"),
    (0.9, 0, "safe"),      # with living reward 0 it is already patient at 0.9
    (0.999, 0, "safe"),    # about 1 with living reward 0: finishes, the safe way
    (0.99, 0.5, "stays"),  # about 1 with a positive living reward: never finishes
])
def test_gamma_rows(gamma, living_reward, expected):
    assert behaviour(GAMMA_MAP, gamma=gamma, living_reward=living_reward, horizon=2000)[0] == expected


def test_demo_presets_for_noise_and_gamma():
    """--noises / --gammas (or the config's demo_noises / demo_gammas): one run per value."""
    import demo
    params = vars(demo.build_parser().parse_args(["mdp", "--config", GAMMA_MAP]))
    data = demo.run_mdp_variants(params)               # mdp_gamma.json has demo_gammas
    assert data["variants"][0]["name"] == "gamma"
    assert [v["stats"]["gamma"] for v in data["variants"]] == [0.01, 0.5, 0.9, 0.99]
    assert data["variant"] == 2                        # the config's own gamma, 0.9
    params = vars(demo.build_parser().parse_args(["mdp", "--config", GAMMA_MAP, "--noises", "0", "2"]))
    data = demo.run_mdp_variants(params)
    assert [v["stats"]["noise"] for v in data["variants"]] == [0, 2]
    # a single --gamma fixes gamma, so the config's demo_gammas are not used
    params = vars(demo.build_parser().parse_args(["mdp", "--config", GAMMA_MAP, "--gamma", "0.5"]))
    assert "variants" not in demo.run_mdp_variants(params)
