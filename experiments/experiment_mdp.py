"""MDP experiments: regenerate every table and figure of the MDP lens, from scratch.

Fixed configs and fixed seeds, so every run gives the same output (except the `time_ms`
columns, which depend on the machine).

Everything is written to results/ (created if missing, ignored by git):
  - tables as CSV, plus the same table as Markdown (.md) for pasting into the report;
  - figures as PNG.

What it produces (report section "Lens 3: Markov decision process"):
  mdp_model            S, A, gamma, rewards, noise and state counts of each map      (Table 8)
  mdp_transition_example   one row T(s, a, .) of the model: it sums to 1             (Table 8)
  mdp_solvers          VI vs PI: iterations, time, max |V_vi - V_pi|                 (4.2)
  mdp_convergence      max |delta V| per VI sweep, V(start) per iteration            (Figure 4)
  mdp_policy_<map>     the optimal policy drawn on each map                          (4.3 a)
  mdp_sweep            normal vs changed gamma / living reward / noise                (Table 9)
  mdp_sweep_routes     the route the policy takes, normal vs changed                  (Figure 5)
  mdp_sweep_curves     death rate and turns as each parameter varies                  (4.3 b)
  mdp_plan_vs_policy   search plan (blind, and with replanning) vs MDP policy        (4.3 c)
  mdp_recap            each row of the parameter recap on its demo map: the policy's
                       behaviour (stays / safe / risky / death), P(goal), P(death)
  mdp_recap_routes     the route of each recap row drawn on its map

Usage, from the repository root:
    python experiments/experiment_mdp.py
    python experiments/experiment_mdp.py --out my_results --episodes 2000

Maps: mdp_cliff.json and mdp_slippery.json (made for these experiments). Both start from the
values in their config; the sweep changes one parameter at a time. The recap uses the two demo
maps mdp_living_noise.json and mdp_gamma.json, one map per row of the parameter recap.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

# This script lives in experiments/: put the repository root on the import path so that
# `rules` and `problems` can be imported. The configs are in experiments/configs/.
ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "experiments" / "configs"
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")                # draw to files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rules
from problems.mdp import (
    DEAD, GOAL, LOSE_TURN, MDPState, compare_plan_and_policy, load_mdp, policy_iteration,
    search_plan, value_iteration,
)

# =============================================================================
# Fixed settings: seeds, configs, sweep values. Change them here and only here.
# =============================================================================
SEED = 0              # episode i of every comparison uses the seed SEED + i
EPISODES = 1000       # episodes per strategy and per setting
MAX_STEPS = 200       # an episode stops after this many actions (counted as a timeout)
THETA = 1e-8          # convergence threshold of VI and PI
MAX_ITER = 10_000     # safety cap on iterations
DEFAULT_OUT = "results"

MAPS = {"cliff": "mdp_cliff.json", "slippery": "mdp_slippery.json"}
SWEEP_MAP = "cliff"   # the map with a risky short way and a safe long way

# Sweep: parameter -> (values compared in Table 9, values of the curve). The normal value
# is the one in the config; the others are the "changed" values.
SWEEP = {
    "gamma": ([0.7, 0.99], [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]),
    "living_reward": ([-3.0, -0.2], [-4, -3, -2, -1.5, -1, -0.5, -0.2]),
    "noise": ([0.5, 2.0], [0, 0.25, 0.5, 0.75, 1, 1.5, 2]),
}

# Parameter recap: the demo maps and the rows checked on them. Each row is
# (map, parameter shown, overrides of the config, behaviour the recap expects). The rows are the
# same as the tests in tests/test_mdp.py (test_living_reward_rows, test_noise_rows, test_gamma_rows).
RECAP_MAPS = {"living_noise": "mdp_living_noise.json", "gamma": "mdp_gamma.json"}
RECAP_HORIZON = {"living_noise": 300, "gamma": 2000}   # turns followed exactly (gamma 0.999 is slow)
RECAP_ROWS = [
    ("living_noise", "living_reward", {"living_reward": 2}, "stays"),
    ("living_noise", "living_reward", {"living_reward": -0.2}, "safe"),
    ("living_noise", "living_reward", {"living_reward": -1}, "risky"),
    ("living_noise", "living_reward", {"living_reward": -5}, "death"),
    ("living_noise", "noise", {"noise": 0, "living_reward": -1}, "safe"),
    ("living_noise", "noise", {"noise": 0.5, "living_reward": -1}, "risky"),
    ("living_noise", "noise", {"noise": 2, "living_reward": -1}, "safe"),
    ("living_noise", "noise", {"noise": 10, "living_reward": -1}, "stays"),
    ("living_noise", "noise", {"noise": 10, "living_reward": -3}, "death"),
    ("gamma", "gamma", {"gamma": 0.5, "living_reward": -1}, "risky"),
    ("gamma", "gamma", {"gamma": 0.99, "living_reward": -1}, "safe"),
    ("gamma", "gamma", {"gamma": 0.5, "living_reward": 0}, "risky"),
    ("gamma", "gamma", {"gamma": 0.9, "living_reward": 0}, "safe"),
    ("gamma", "gamma", {"gamma": 0.999, "living_reward": 0}, "safe"),
    ("gamma", "gamma", {"gamma": 0.99, "living_reward": 0.5}, "stays"),
]
SAFE_DEATH = 0.005    # P(death) below this: the policy counts as safe
STAYS_DONE = 0.01     # P(goal) + P(death) below this: the policy never finishes
DEATH_MOSTLY = 0.5    # P(death) at or above this: the policy counts as a death policy

# Figures: one colour per strategy, recessive text and grid (same style as the search script)
COLOR_POLICY = "#257de0"
COLOR_PLAN = "#b4b4b4"
COLOR_REPLAN = "#6b6b6b"
COLOR_DEAD = "#d23c3c"
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"


# =============================================================================
# Output helpers
# =============================================================================
def markdown_table(df: pd.DataFrame) -> str:
    """The table as Markdown, for pasting into the report."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule] + rows) + "\n"


def save_table(df: pd.DataFrame, out: pathlib.Path, name: str) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(markdown_table(df), encoding="utf-8")
    print(f"  wrote {name}.csv / .md")


def save_figure(fig, out: pathlib.Path, name: str) -> None:
    # Software metadata off: the PNG bytes then only depend on the drawing.
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"  wrote {name}.png")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def r2(x):
    return None if x is None else round(float(x), 2)


# =============================================================================
# Reading a policy: the route it intends, and the risks on it
# =============================================================================
def intended_route(mdp, policy: dict) -> list:
    """Follow pi from the start assuming every action succeeds: [(state, action), ...]."""
    s, route = mdp.initial_state(), []
    for _ in range(MAX_STEPS):
        if mdp.is_terminal(s):
            break
        a = policy[s]
        route.append((s, a))
        s = mdp.intended(s, a)
    return route


def deadly_actions(mdp, route: list) -> int:
    """How many actions on the route can kill the runner (some outcome is DEAD)."""
    return sum(any(s2 == DEAD for _, s2 in mdp.transitions(s, a)) for s, a in route)


def describe_route(mdp, route: list) -> str:
    """E.g. '7 turns, cells (3,0) (3,1) ... (3,8), 2 deadly jumps'."""
    turns = sum(1 for _, a in route if a.ends_turn)
    cells = [route[0][0].pos] + [a.dest for _, a in route if a.dest is not None] if route else []
    path = " ".join(f"({r},{c})" for r, c in cells)
    return f"{turns} turns, {deadly_actions(mdp, route)} deadly jump(s): {path}"


# =============================================================================
# Drawing a map with a policy and a route
# =============================================================================
def draw_map(ax, mdp, policy: dict | None = None, route: list | None = None, title: str = ""):
    """Top view of the map: heights in grey, pits black, slippery cells blue with p, goal red,
    start S. pi(s) as arrows for the states with full stamina, not mid-turn, no lost turn
    (one slice of the state space: one cell holds several states). The route as a thick line."""
    world = mdp.world
    n, m = world.shape
    hmax = max(1, int(world.heights.max()))
    for r in range(n):
        for c in range(m):
            if rules.is_pit(world, (r, c)):
                color = "#0a0a0a"
            elif (r, c) == mdp.goal:
                color = "#f6c9c6"
            elif rules.is_slippery(world, (r, c)):
                color = "#cfe3f7"
            else:
                shade = 0.93 - 0.25 * (rules.height(world, (r, c)) - 1) / hmax
                color = (shade, shade, shade)
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=color, edgecolor="white", lw=1.5))
            if rules.is_slippery(world, (r, c)):
                ax.text(c + 0.5, r + 0.85, f"p {rules.slip_success_prob(world, (r, c)):g}",
                        ha="center", va="center", fontsize=7, color=COLOR_MUTED)
    gr, gc = mdp.goal
    ax.text(gc + 0.5, gr + 0.5, "GOAL", ha="center", va="center", fontsize=7, weight="bold", color="#b00500")
    sr, sc = mdp.runner.start
    ax.text(sc + 0.15, sr + 0.2, "S", ha="center", va="center", fontsize=8, weight="bold", color=COLOR_TEXT)

    if policy is not None:
        for r in range(n):
            for c in range(m):
                s = MDPState((r, c), mdp.runner.max_stamina)
                a = policy.get(s)
                if a is None:
                    continue
                if a.dest is None:          # rest (or end turn): a letter
                    ax.text(c + 0.5, r + 0.5, "R" if a.kind.name == "REST" else "E",
                            ha="center", va="center", fontsize=8, color=COLOR_MUTED)
                    continue
                dr, dc = a.dest[0] - r, a.dest[1] - c
                ax.annotate("", xy=(c + 0.5 + 0.38 * dc, r + 0.5 + 0.38 * dr), xytext=(c + 0.5, r + 0.5),
                            arrowprops=dict(arrowstyle="->", color=COLOR_MUTED, lw=1,
                                            linestyle="--" if a.kind.name == "JUMP" else "-"))
    if route:
        xs = [route[0][0].pos[1] + 0.5] + [a.dest[1] + 0.5 for _, a in route if a.dest is not None]
        ys = [route[0][0].pos[0] + 0.5] + [a.dest[0] + 0.5 for _, a in route if a.dest is not None]
        ax.plot(xs, ys, color=COLOR_POLICY, lw=3, alpha=0.85, solid_capstyle="round")
        for s, a in route:                  # mark the deadly jumps
            if any(s2 == DEAD for _, s2 in mdp.transitions(s, a)):
                ax.plot(a.dest[1] + 0.5, a.dest[0] + 0.5, "o", ms=7, color=COLOR_DEAD)
    ax.set_xlim(0, m)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, color=COLOR_TEXT, loc="left")
    for side in ax.spines.values():
        side.set_visible(False)


# =============================================================================
# Experiments
# =============================================================================
def model_tables(out: pathlib.Path) -> dict:
    """Table 8 numbers for every map, one example transition row, and the solved MDPs."""
    rows, solved = [], {}
    for name, config in MAPS.items():
        mdp = load_mdp(str(CONFIGS / config))
        model = mdp.model()
        n_actions = [len(choices) for s, choices in model.items() if choices]
        n, m = mdp.world.shape
        rows.append({
            "map": name, "config": config, "size": f"{n} x {m}",
            "start": str(mdp.runner.start), "goal": str(mdp.goal),
            "state_bound": mdp.state_space_size(), "reachable_states": len(model),
            "mean_actions": round(float(np.mean(n_actions)), 2), "max_actions": max(n_actions),
            "gamma": mdp.gamma, "living_reward": mdp.living_reward,
            "goal_reward": mdp.goal_reward, "death_reward": mdp.death_reward, "noise": mdp.noise,
        })
        solved[name] = mdp
    save_table(pd.DataFrame(rows), out, "mdp_model")

    # One row of T: the first deadly jump of the search plan on the cliff map.
    mdp = solved[SWEEP_MAP]
    s = mdp.initial_state()
    for a in search_plan(mdp):
        if any(s2 == DEAD for _, s2 in mdp.transitions(s, a)):
            break
        s = mdp.intended(s, a)
    trows = [{"state": f"pos {s.pos}, stamina {s.stamina}, chain {s.chain}, skip {s.skip}",
              "action": f"{a.kind.name} -> {a.dest}",
              "next_state": s2 if isinstance(s2, str) else
              f"pos {s2.pos}, stamina {s2.stamina}, chain {s2.chain}, skip {s2.skip}",
              "probability": round(p, 6), "reward": mdp.reward(s, a, s2)}
             for p, s2 in mdp.transitions(s, a)]
    trows.append({"state": "", "action": "", "next_state": "sum",
                  "probability": round(sum(r["probability"] for r in trows), 6), "reward": ""})
    save_table(pd.DataFrame(trows), out, "mdp_transition_example")
    return solved


def solver_experiments(solved: dict, out: pathlib.Path) -> dict:
    """VI and PI on every map: iterations, time, agreement; convergence curves (Figure 4)."""
    rows, results = [], {}
    for name, mdp in solved.items():
        start = mdp.initial_state()
        t0 = time.perf_counter()
        vi = value_iteration(mdp, THETA, MAX_ITER)
        t_vi = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        pi = policy_iteration(mdp, THETA, MAX_ITER)
        t_pi = 1000 * (time.perf_counter() - t0)
        same = sum(vi.policy[s] == pi.policy[s] for s in vi.policy)
        rows.append({
            "map": name, "theta": THETA,
            "vi_iterations": vi.iterations, "vi_time_ms": round(t_vi, 1),
            "pi_iterations": pi.iterations, "pi_time_ms": round(t_pi, 1),
            "V_start_vi": round(vi.V[start], 6), "V_start_pi": round(pi.V[start], 6),
            "max_abs_V_diff": f"{max(abs(vi.V[s] - pi.V[s]) for s in vi.V):.1e}",
            "same_action": f"{same}/{len(vi.policy)}",
        })
        results[name] = (vi, pi)
    save_table(pd.DataFrame(rows), out, "mdp_solvers")

    # Convergence data and Figure 4.
    conv = []
    for name, (vi, pi) in results.items():
        for k, (d, v) in enumerate(zip(vi.history, vi.v_start), start=1):
            conv.append({"map": name, "algo": "VI", "iteration": k, "max_delta_V": d, "V_start": v})
        for k, (changed, v) in enumerate(zip(pi.history, pi.v_start), start=1):
            conv.append({"map": name, "algo": "PI", "iteration": k, "actions_changed": changed, "V_start": v})
    pd.DataFrame(conv).to_csv(out / "mdp_convergence.csv", index=False)
    print("  wrote mdp_convergence.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, (vi, pi) in results.items():
        ls = "-" if name == SWEEP_MAP else "--"
        axes[0].semilogy(range(1, len(vi.history) + 1), vi.history, ls, color=COLOR_POLICY, label=name)
        axes[1].plot(range(1, len(vi.v_start) + 1), vi.v_start, ls, color=COLOR_POLICY, label=f"VI, {name}")
        axes[1].plot(range(1, len(pi.v_start) + 1), pi.v_start, ls, marker="o", ms=4,
                     color=COLOR_REPLAN, label=f"PI, {name}")
    axes[0].axhline(THETA, color=COLOR_MUTED, lw=0.8, ls=":")
    axes[0].text(1, THETA * 3, f"theta = {THETA:g}", fontsize=8, color=COLOR_MUTED)
    axes[0].set(xlabel="VI sweep", ylabel="max |V_k+1 - V_k| (log scale)")
    axes[0].set_title("Value iteration: largest change per sweep", fontsize=10, loc="left")
    axes[1].set(xlabel="iteration (VI sweep, or PI improvement step)", ylabel="V(start)")
    axes[1].set_title("V(start): PI needs far fewer iterations", fontsize=10, loc="left")
    for ax in axes:
        ax.grid(color=COLOR_GRID)
        ax.legend(fontsize=8, frameon=False)
    save_figure(fig, out, "mdp_convergence")

    # The optimal policy drawn on each map.
    for name, (vi, _) in results.items():
        mdp = solved[name]
        fig, ax = plt.subplots(figsize=(0.75 * mdp.world.shape[1] + 1, 0.75 * mdp.world.shape[0] + 0.6))
        route = intended_route(mdp, vi.policy)
        draw_map(ax, mdp, vi.policy, route,
                 f"{name}: optimal policy (full stamina) and its route — {describe_route(mdp, route).split(':')[0]}")
        save_figure(fig, out, f"mdp_policy_{name}")
    return results


def evaluate(mdp, policy: dict, plan: list) -> dict:
    """Episode statistics of the policy, the blind plan and the replanning plan."""
    return compare_plan_and_policy(mdp, plan, policy, EPISODES, SEED, MAX_STEPS)


def sweep_experiments(out: pathlib.Path) -> None:
    """Table 9: one parameter changed at a time on the cliff map, against the normal values."""
    config = str(CONFIGS / MAPS[SWEEP_MAP])
    normal = load_mdp(config)
    normal_values = {"gamma": normal.gamma, "living_reward": normal.living_reward, "noise": normal.noise}

    def run(param=None, value=None):
        mdp = load_mdp(config, **({param: value} if param else {}))
        vi = value_iteration(mdp, THETA, MAX_ITER)
        stats = evaluate(mdp, vi.policy, search_plan(mdp))
        return mdp, vi, stats

    base_mdp, base_vi, base_stats = run()
    base_route = intended_route(base_mdp, base_vi.policy)
    rows, route_panels = [], []

    def row(param, value, mdp, vi, stats, route, label):
        pol, plan = stats["policy"], stats["plan"]
        changed = "—" if label == "normal" else (
            "same route as normal" if [a for _, a in route] == [a for _, a in base_route]
            else "different route")
        return {
            "parameter": param, "value": value, "setting": label,
            "V_start": round(vi.V[mdp.initial_state()], 3),
            "policy_success": pct(pol["goal"]), "policy_death": pct(pol["dead"]),
            "policy_turns_to_goal": r2(pol["mean_turns_to_goal"]),
            "plan_success": pct(plan["goal"]), "plan_death": pct(plan["dead"]),
            "policy_route": describe_route(mdp, route), "what_changed": changed,
        }

    for param, (changed_values, _) in SWEEP.items():
        rows.append(row(param, normal_values[param], base_mdp, base_vi, base_stats, base_route, "normal"))
        for value in changed_values:
            mdp, vi, stats = run(param, value)
            route = intended_route(mdp, vi.policy)
            rows.append(row(param, value, mdp, vi, stats, route, "changed"))
            route_panels.append((param, value, mdp, vi, route))
    save_table(pd.DataFrame(rows), out, "mdp_sweep")

    # Figure 5: the policy's route, normal vs each changed value.
    ncols = 1 + max(len(v[0]) for v in SWEEP.values())
    nrows = len(SWEEP)
    w, h = base_mdp.world.shape[1], base_mdp.world.shape[0]
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * (0.42 * w + 0.4), nrows * (0.42 * h + 0.7)))
    for i, param in enumerate(SWEEP):
        draw_map(axes[i][0], base_mdp, base_vi.policy, base_route,
                 f"{param} = {normal_values[param]:g} (normal)\n{describe_route(base_mdp, base_route).split(':')[0]}")
        panels = [p for p in route_panels if p[0] == param]
        for j, (_, value, mdp, vi, route) in enumerate(panels, start=1):
            draw_map(axes[i][j], mdp, vi.policy, route,
                     f"{param} = {value:g}\n{describe_route(mdp, route).split(':')[0]}")
    fig.suptitle("Cliff map: the policy's route (blue) when one parameter changes; red dots = jumps that can kill",
                 fontsize=10, x=0.01, ha="left", color=COLOR_TEXT)
    save_figure(fig, out, "mdp_sweep_routes")

    # Curves: death rate and turns to goal as each parameter varies.
    curve_rows = []
    for param, (_, values) in SWEEP.items():
        for value in values:
            mdp, vi, stats = run(param, value)
            route = intended_route(mdp, vi.policy)
            curve_rows.append({
                "parameter": param, "value": value,
                "V_start": round(vi.V[mdp.initial_state()], 3),
                "policy_success": stats["policy"]["goal"], "policy_death": stats["policy"]["dead"],
                "policy_turns_to_goal": r2(stats["policy"]["mean_turns_to_goal"]),
                "deadly_jumps_on_route": deadly_actions(mdp, route),
                "plan_death": stats["plan"]["dead"],
            })
    curves = pd.DataFrame(curve_rows)
    save_table(curves, out, "mdp_sweep_curves")

    fig, axes = plt.subplots(1, len(SWEEP), figsize=(4.2 * len(SWEEP), 3.6), sharey=True)
    for ax, param in zip(axes, SWEEP):
        df = curves[curves.parameter == param]
        ax.plot(df.value, 100 * df.policy_death, "o-", color=COLOR_POLICY, label="MDP policy")
        ax.plot(df.value, 100 * df.plan_death, "s--", color=COLOR_PLAN, label="search plan")
        ax.axvline(normal_values[param], color=COLOR_MUTED, lw=0.8, ls=":")
        ax.set(xlabel=param + "  (dotted: normal value)")
        ax.set_title(f"Deaths vs {param}", fontsize=10, loc="left")
        ax.grid(color=COLOR_GRID)
    axes[0].set_ylabel(f"episodes that die (%), {EPISODES} runs")
    axes[0].legend(fontsize=8, frameon=False)
    save_figure(fig, out, "mdp_sweep_curves")


def plan_vs_policy_experiments(results: dict, solved: dict, out: pathlib.Path) -> None:
    """The search plan run in the stochastic world, as is and with replanning, vs the policy."""
    rows = []
    names = {"plan": "search plan, blind", "replan": "search plan, replans after a failure",
             "policy": "MDP policy"}
    for name, (vi, _) in results.items():
        mdp = solved[name]
        plan = search_plan(mdp)
        stats = evaluate(mdp, vi.policy, plan)
        for key, label in names.items():
            st = stats[key]
            rows.append({
                "map": name, "strategy": label, "episodes": EPISODES,
                "success": pct(st["goal"]), "death": pct(st["dead"]),
                "stuck": pct(st["stuck"]), "timeout": pct(st["max_steps"]),
                "turns_to_goal": r2(st["mean_turns_to_goal"]),
                "mean_reward": r2(st["mean_reward"]), "mean_replans": r2(st["mean_replans"]),
                "plan_turns": sum(a.ends_turn for a in plan),
            })
    df = pd.DataFrame(rows)
    save_table(df, out, "mdp_plan_vs_policy")

    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 3.6), sharey=True)
    colors = [COLOR_PLAN, COLOR_REPLAN, COLOR_POLICY]
    for ax, name in zip(np.atleast_1d(axes), results):
        sub = df[df["map"] == name]
        x = np.arange(len(sub))
        success = [float(v.rstrip("%")) for v in sub.success]
        death = [float(v.rstrip("%")) for v in sub.death]
        stuck = [float(v.rstrip("%")) for v in sub.stuck]
        ax.bar(x, success, color=colors, label="reached the goal")
        ax.bar(x, death, bottom=success, color=COLOR_DEAD, label="died")
        ax.bar(x, stuck, bottom=np.add(success, death), color="#f0c36d", label="stuck (plan broken)")
        for xi, s, t in zip(x, success, sub.turns_to_goal):
            ax.text(xi, s / 2, f"{s:.0f}%\n{t} turns", ha="center", va="center", fontsize=8, color="white")
        ax.set_xticks(x, ["plan\n(blind)", "plan +\nreplanning", "MDP\npolicy"], fontsize=8)
        ax.set_title(f"{name} map", fontsize=10, loc="left")
        ax.grid(axis="y", color=COLOR_GRID)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel(f"% of {EPISODES} episodes")
    np.atleast_1d(axes)[-1].legend(fontsize=8, frameon=False, loc="lower right")
    save_figure(fig, out, "mdp_plan_vs_policy")


def exact_outcome(mdp, policy: dict, horizon: int) -> tuple[str, float, float]:
    """Follow the policy EXACTLY (the whole distribution over states, no sampling) for `horizon`
    steps. Returns (behaviour, P(goal), P(death)), behaviour one of:
    'stays'  never reaches the goal and never dies   'safe'   reaches the goal, never dies
    'risky'  some deaths, but under half             'death'  dies more often than not."""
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
    if p_goal + p_dead < STAYS_DONE:
        kind = "stays"
    elif p_dead < SAFE_DEATH:
        kind = "safe"
    else:
        kind = "risky" if p_dead < DEATH_MOSTLY else "death"
    return kind, p_goal, p_dead


def recap_experiments(out: pathlib.Path) -> None:
    """The parameter recap on its two demo maps: one row per (parameter, value), the behaviour
    of the optimal policy and its exact chances of reaching the goal or dying."""
    rows, panels = [], []
    for map_name, param, overrides, expected in RECAP_ROWS:
        mdp = load_mdp(str(CONFIGS / RECAP_MAPS[map_name]), **overrides)
        vi = value_iteration(mdp, THETA, MAX_ITER)
        kind, p_goal, p_dead = exact_outcome(mdp, vi.policy, RECAP_HORIZON[map_name])
        route = intended_route(mdp, vi.policy)
        finishes = route and mdp.is_terminal(mdp.intended(*route[-1]))
        rows.append({
            "map": RECAP_MAPS[map_name], "parameter": param, "value": overrides[param],
            "living_reward": mdp.living_reward, "noise": mdp.noise, "gamma": mdp.gamma,
            "V_start": round(vi.V[mdp.initial_state()], 3),
            "behaviour": kind, "expected": expected, "as_expected": kind == expected,
            "P_goal": pct(p_goal), "P_death": pct(p_dead),
            "route": describe_route(mdp, route).split(":")[0] if finishes else "never reaches the goal",
        })
        panels.append((map_name, param, overrides, mdp, vi, route if finishes else None, kind))
    save_table(pd.DataFrame(rows), out, "mdp_recap")

    # One figure: a row of panels per parameter, the policy's route on its map.
    groups = list(dict.fromkeys(p[1] for p in panels))
    ncols = max(sum(p[1] == g for p in panels) for g in groups)
    fig, axes = plt.subplots(len(groups), ncols, figsize=(ncols * 4.2, len(groups) * 3.0), squeeze=False)
    for i, group in enumerate(groups):
        mine = [p for p in panels if p[1] == group]
        for j in range(ncols):
            ax = axes[i][j]
            if j >= len(mine):
                ax.axis("off")
                continue
            _, param, overrides, mdp, vi, route, kind = mine[j]
            label = ", ".join(f"{k} {v:g}" for k, v in overrides.items())
            draw_map(ax, mdp, None, route, f"{label}\n{kind}")
    fig.suptitle("Parameter recap: the optimal policy's route on each demo map; red dots = jumps that can kill",
                 fontsize=10, x=0.01, ha="left", color=COLOR_TEXT)
    save_figure(fig, out, "mdp_recap_routes")


def main(argv: list[str] | None = None) -> None:
    global EPISODES
    parser = argparse.ArgumentParser(description="Regenerate every table and figure of the MDP lens.")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    parser.add_argument("--episodes", type=int, default=EPISODES,
                        help=f"episodes per strategy and setting (default: {EPISODES})")
    args = parser.parse_args(argv)
    EPISODES = args.episodes
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("MDP model")
    solved = model_tables(out)
    print("Value iteration and policy iteration")
    results = solver_experiments(solved, out)
    print("Parameter sweep")
    sweep_experiments(out)
    print("Search plan vs MDP policy")
    plan_vs_policy_experiments(results, solved, out)
    print("Parameter recap on the demo maps")
    recap_experiments(out)
    print(f"done: results in {out.resolve()}")


if __name__ == "__main__":
    main()
