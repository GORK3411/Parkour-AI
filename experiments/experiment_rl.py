"""RL experiments (bonus lens): regenerate every RL table and figure, from scratch.

The agent learns with Q-learning from env.reset() / env.step() only. The model is used only
afterwards, to GRADE the learned greedy policy exactly against value iteration's policy pi*:
    regret = V^{pi*}(s0) - V^{pi_Q}(s0)       (0 = as good as value iteration)
Every setting (episodes, step size, exploration, seeds, evaluation precision) comes from each
config's "rl" block; the only flags are --out, --configs and --episodes (smoke tests).

Written to results/ (created if missing, ignored by git): CSV + Markdown tables, PNG figures.
  rl_settings              the "rl" block of each map
  rl_learning_curve        regret of the greedy policy during training, per step size, mean and
                           min-max over the agent seeds; training return while exploring
  rl_vs_vi                 learned policy vs pi*: values, regret, agreement, rollouts
  rl_vs_vi (png)           success / death of the learned policy vs pi*
  rl_routes_<map>          the learned route next to pi*'s route
  rl_living_reward_flip    does Q-learning find the same route flip as value iteration?

Usage, from the repository root:
    python experiments/experiment_rl.py
    python experiments/experiment_rl.py --episodes 200 --out /tmp/rl   # quick check
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "experiments" / "configs"      # map names in --configs are looked up here
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_mdp import describe_route, draw_map, intended_route, markdown_table, pct, r2
from problems.mdp import load_mdp, simulate_policy
from problems.rl import (
    agreement, check_settings, evaluate_exactly, greedy_policy, load_env, load_rl_settings,
    optimal_policy, regret, train, values,
)

DEFAULT_OUT = "results"
DEFAULT_CONFIGS = ["mdp_cliff.json", "mdp_slippery.json"]

COLOR_RL = "#257de0"
COLOR_CONSTANT = "#e08a25"
COLOR_VI = "#191919"
COLOR_DEAD = "#d23c3c"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"
COLOR_VISITS = "#8a8a8a"
STEP_COLORS = {"rescaled": COLOR_RL, "visits": COLOR_VISITS, "constant": COLOR_CONSTANT}
STEP_LABELS = {"rescaled": "alpha = 1/(1+(1-gamma)N)", "visits": "alpha = 1/N(s,a)"}


def save_table(df: pd.DataFrame, out: pathlib.Path, name: str) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(markdown_table(df), encoding="utf-8")
    print(f"  wrote {name}.csv / .md")


def save_figure(fig, out: pathlib.Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"  wrote {name}.png")


def map_name(config: str) -> str:
    return pathlib.Path(config).stem.replace("mdp_", "")


def discounted(rewards: list, gamma: float) -> float:
    return sum(r * gamma ** t for t, r in enumerate(rewards))


# =============================================================================
# One training run, graded during training (on the model, never on the env)
# =============================================================================
def train_and_grade(config: str, rl: dict, step_size: str, seed: int, episodes: int, overrides=None):
    """Train once; grade the greedy policy every eval_every episodes, at episode 0 and at the
    last episode. Returns (result, curve [(episode, regret)], env, mdp, reference)."""
    overrides = overrides or {}
    mdp = load_mdp(config, **overrides)
    settings = {**rl, "step_size": step_size}
    check_settings(mdp, settings)
    reference = optimal_policy(mdp, rl["theta_vi"], rl["eval_max_iter"])
    env = load_env(config, rl["world_seed"], **overrides)
    states = list(mdp.model())
    curve = []

    def grade(k, result):              # uses the model only: does not touch env's random numbers
        if k == 0 or (k + 1) % rl["eval_every"] == 0 or k == episodes - 1:
            curve.append((k + 1, regret(mdp, greedy_policy(result, env, states), reference, rl)[2]))

    result = train(env, settings, seed, grade, episodes)
    return result, curve, env, mdp, reference


# =============================================================================
# Experiments
# =============================================================================
def learning_curves(configs: list, settings: dict, episodes_of: dict, out: pathlib.Path) -> dict:
    """Regret during training for each step size, over the agent seeds. Returns the runs of the
    main step size, reused by the comparison table."""
    rows, runs = [], {}
    fig, axes = plt.subplots(2, len(configs), figsize=(5.6 * len(configs), 7), squeeze=False)
    for j, config in enumerate(configs):
        rl, name, episodes = settings[config], map_name(config), episodes_of[config]
        for step_size in rl["compare_step_sizes"]:
            curves, returns = [], []
            for seed in rl["agent_seeds"]:
                result, curve, env, mdp, reference = train_and_grade(config, rl, step_size, seed, episodes)
                curves.append(curve)
                returns.append(result.returns)
                if step_size == rl["step_size"]:
                    runs.setdefault(config, []).append((seed, result, env, mdp, reference))
                rows += [{"map": name, "step_size": step_size, "agent_seed": seed, "episode": e,
                          "regret": round(g, 6)} for e, g in curve]
            x = [e for e, _ in curves[0]]
            g = np.array([[v for _, v in c] for c in curves])
            color = STEP_COLORS.get(step_size, COLOR_MUTED)
            label = STEP_LABELS.get(step_size, f"constant alpha = {rl['alpha']}")
            axes[0][j].plot(x, g.mean(axis=0), color=color, label=label)
            axes[0][j].fill_between(x, g.min(axis=0), g.max(axis=0), color=color, alpha=0.15)
            w = rl["smoothing_window"]
            smooth = np.array([np.convolve(r, np.ones(w) / w, mode="valid") for r in returns]).mean(axis=0)
            axes[1][j].plot(np.arange(w, w + len(smooth)), smooth, color=color, label=label)
        axes[0][j].axhline(0, color=COLOR_VI, lw=0.8, ls=":")
        axes[0][j].set_title(f"{name}: regret of the greedy policy (0 = value iteration)",
                             fontsize=10, loc="left")
        axes[0][j].set(xlabel="training episodes", ylabel="V^pi*(s0) - V^piQ(s0)")
        axes[1][j].set_title(f"{name}: return per episode while exploring (moving average {rl['smoothing_window']})",
                             fontsize=10, loc="left")
        axes[1][j].set(xlabel="training episodes", ylabel="total reward")
        for ax in (axes[0][j], axes[1][j]):
            ax.grid(color=COLOR_GRID)
            ax.legend(fontsize=8, frameon=False)
    fig.text(0.01, -0.01, "Band = min-max over the agent seeds. Regret is exact (policy evaluation on the "
             "model) and reported as 0 within regret_tolerance.", fontsize=8, color=COLOR_MUTED)
    fig.tight_layout()
    save_figure(fig, out, "rl_learning_curve")
    df = pd.DataFrame(rows)
    df.to_csv(out / "rl_learning_curve.csv", index=False)
    print("  wrote rl_learning_curve.csv")
    return runs


def rollouts(mdp, policy: dict, rl: dict) -> dict:
    eps = [simulate_policy(mdp, policy, rl["eval_seed"] + i, rl["max_steps"]) for i in range(rl["eval_episodes"])]
    reached = [e.turns for e in eps if e.outcome == "goal"]
    return {"success": sum(e.outcome == "goal" for e in eps) / len(eps),
            "death": sum(e.outcome == "dead" for e in eps) / len(eps),
            "turns": sum(reached) / len(reached) if reached else None,
            "return": sum(discounted(e.rewards, mdp.gamma) for e in eps) / len(eps)}


def comparison(runs: dict, settings: dict, out: pathlib.Path) -> None:
    """Learned greedy policy vs pi*, per map and agent seed, plus pi* itself."""
    rows = []
    for config, seed_runs in runs.items():
        rl, name = settings[config], map_name(config)
        for seed, result, env, mdp, reference in seed_runs:
            states = list(mdp.model())
            policy = greedy_policy(result, env, states)
            v_ref, v_pi, gap = regret(mdp, policy, reference, rl)
            V_ref = evaluate_exactly(mdp, reference, rl["theta_eval"], rl["eval_max_iter"])
            same, compared = agreement(mdp, policy, reference, V_ref, rl["tie_tolerance"])
            roll = rollouts(mdp, policy, rl)
            route = intended_route(mdp, policy)
            rows.append({
                "map": name, "policy": f"Q-learning, seed {seed}", "step_size": rl["step_size"],
                "episodes": len(result.returns), "env_steps": result.env_steps,
                "V_pi_star_s0": round(v_ref, 4), "V_learned_s0": round(v_pi, 4), "regret": round(gap, 4),
                "V_Q_s0_agent_estimate": round(values(result, env, [mdp.initial_state()])[mdp.initial_state()], 4),
                "agreement": f"{same}/{compared}", "success": pct(roll["success"]), "death": pct(roll["death"]),
                "turns_to_goal": r2(roll["turns"]), "discounted_return": r2(roll["return"]),
                "route": describe_route(mdp, route),
                "same_route_as_vi": [a for _, a in route] == [a for _, a in intended_route(mdp, reference)],
            })
        mdp, reference = seed_runs[0][3], seed_runs[0][4]
        roll = rollouts(mdp, reference, rl)
        v_ref = evaluate_exactly(mdp, reference, rl["theta_eval"], rl["eval_max_iter"])[mdp.initial_state()]
        rows.append({
            "map": name, "policy": "value iteration (pi*)", "step_size": "-", "episodes": "-",
            "env_steps": "- (uses the model)", "V_pi_star_s0": round(v_ref, 4), "V_learned_s0": round(v_ref, 4),
            "regret": 0.0, "V_Q_s0_agent_estimate": "-", "agreement": "-",
            "success": pct(roll["success"]), "death": pct(roll["death"]),
            "turns_to_goal": r2(roll["turns"]), "discounted_return": r2(roll["return"]),
            "route": describe_route(mdp, intended_route(mdp, reference)), "same_route_as_vi": True,
        })
    df = pd.DataFrame(rows)
    save_table(df, out, "rl_vs_vi")

    # bar chart: success / death, learned (mean over seeds) vs pi*
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 3.6), squeeze=False)
    for ax, (config, _) in zip(axes[0], runs.items()):
        sub = df[df["map"] == map_name(config)]
        learned = sub[sub["policy"] != "value iteration (pi*)"]
        vi = sub[sub["policy"] == "value iteration (pi*)"].iloc[0]
        num = lambda col: [float(v.rstrip("%")) for v in col]
        succ = [np.mean(num(learned["success"])), float(vi["success"].rstrip("%"))]
        dead = [np.mean(num(learned["death"])), float(vi["death"].rstrip("%"))]
        x = np.arange(2)
        ax.bar(x, succ, color=[COLOR_RL, COLOR_VI], label="reached the goal")
        ax.bar(x, dead, bottom=succ, color=COLOR_DEAD, label="died")
        for xi, s in zip(x, succ):
            ax.text(xi, s / 2, f"{s:.0f}%", ha="center", va="center", color="white", fontsize=9)
        ax.set_xticks(x, ["Q-learning\n(mean over seeds)", "value iteration\n(pi*)"], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(f"{map_name(config)} map", fontsize=10, loc="left")
        ax.grid(axis="y", color=COLOR_GRID)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel(f"% of {settings[next(iter(runs))]['eval_episodes']} rollouts")
    axes[0][-1].legend(fontsize=8, frameon=False, loc="lower right")
    save_figure(fig, out, "rl_vs_vi")

    # routes: learned (first seed) next to pi*
    for config, seed_runs in runs.items():
        seed, result, env, mdp, reference = seed_runs[0]
        policy = greedy_policy(result, env, list(mdp.model()))
        w = 0.42 * mdp.world.shape[1] + 0.4
        fig, axes = plt.subplots(1, 2, figsize=(2 * w + 0.5, 0.42 * mdp.world.shape[0] + 1.0))
        for ax, pol, title in [(axes[0], policy, f"Q-learning (seed {seed})"), (axes[1], reference, "value iteration (pi*)")]:
            route = intended_route(mdp, pol)
            draw_map(ax, mdp, pol, route, f"{title}\n{describe_route(mdp, route).split(':')[0]}")
        save_figure(fig, out, f"rl_routes_{map_name(config)}")


def living_reward_flip(config: str, rl: dict, episodes: int, out: pathlib.Path) -> None:
    """For each value of the config's demo_living_rewards: VI is re-solved for that value, and
    Q-learning (first agent seed) learns from scratch. Same route? Regret?"""
    with open(config) as f:
        values_ = json.load(f)["mdp"].get("demo_living_rewards", [])
    if not values_:
        return
    rows = []
    seed = rl["agent_seeds"][0]
    for lr in values_:
        result, _, env, mdp, reference = train_and_grade(config, rl, rl["step_size"], seed, episodes,
                                                         {"living_reward": lr})
        policy = greedy_policy(result, env, list(mdp.model()))
        v_ref, v_pi, gap = regret(mdp, policy, reference, rl)
        learned, best = intended_route(mdp, policy), intended_route(mdp, reference)
        rows.append({"map": map_name(config), "living_reward": lr, "agent_seed": seed,
                     "vi_route": describe_route(mdp, best), "learned_route": describe_route(mdp, learned),
                     "same_route": [a for _, a in learned] == [a for _, a in best],
                     "V_pi_star_s0": round(v_ref, 4), "V_learned_s0": round(v_pi, 4), "regret": round(gap, 4)})
    save_table(pd.DataFrame(rows), out, "rl_living_reward_flip")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate every table and figure of the RL lens.")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="maps with an \"rl\" block, in experiments/configs/ or absolute paths")
    parser.add_argument("--episodes", type=int, help="override every config's episodes (quick checks)")
    args = parser.parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = [c if pathlib.Path(c).is_absolute() else str(CONFIGS / c) for c in args.configs]
    settings = {c: load_rl_settings(c) for c in configs}
    episodes_of = {c: args.episodes or settings[c]["episodes"] for c in configs}

    print("Settings")
    save_table(pd.DataFrame([{"map": map_name(c), **{k: (str(v) if isinstance(v, list) else v)
                                                      for k, v in settings[c].items()}} for c in configs]),
               out, "rl_settings")
    print("Learning curves")
    runs = learning_curves(configs, settings, episodes_of, out)
    print("Learned policy vs value iteration")
    comparison(runs, settings, out)
    print("Living reward flip")
    for c in configs:
        living_reward_flip(c, settings[c], episodes_of[c], out)
    print(f"done: results in {out.resolve()}")


if __name__ == "__main__":
    main()
