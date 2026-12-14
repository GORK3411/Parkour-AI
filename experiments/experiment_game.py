"""Game (adversarial) experiments: the 2 x 2 comparison and the minimax-vs-alpha-beta node counts.

Regenerates the tables (CSV + Markdown) and the figures (PNG) of the game lens into results/,
with fixed seeds, so two runs give the same numbers.

What it produces
  game_2x2_<map>.csv / .md      one row per cell of the 2 x 2: runner algorithm x chaser
                                algorithm, each in {minimax, expectimax}. Reports the runner /
                                chaser / draw rate and the average nodes each side expanded.
  game_2x2_outcomes.png         the runner-win rate of every cell, one heat-map per map.
  game_node_counts.csv / .md    nodes expanded by minimax vs alpha-beta and by expectimax vs
                                expectimax-alpha-beta, from the initial state, depth 1..N.
  game_node_counts.png          those node counts as grouped bars, one group per map.
  game_summary.csv / .md        one line per map: the optimal-vs-optimal outcome and the
                                runner's win rate against a random chaser.

The algorithms are called exactly as the game lens exposes them; no game code is changed.
Pruning never changes the chosen move (the node-count table shows the two agree on the value),
so the 2 x 2 grid runs the pruned variants (alpha-beta, expectimax-alpha-beta): same play, fewer
nodes, so 30 games per cell on a 12 x 12 map still finish quickly.

Usage, from the repository root:
    python experiments/experiment_game.py
    python experiments/experiment_game.py --depth 3 --games 50 --out my_results
"""
from __future__ import annotations

import argparse
import pathlib
import random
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
from problems.game.game_problem import GameProblem
from problems.game.adversarial import (
    Stats, alpha_beta, expectimax, expectimax_alpha_beta, minimax,
)

# =============================================================================
# Fixed settings: seeds, maps, sizes. Change them here and only here.
# =============================================================================
SEED = 0
DEFAULT_OUT = "results"

MAPS = {
    "default": "config.json",
    "advantage_runner": "config_advantage_runner.json",
    "advantage_chaser": "config_advantage_chaser.json",
    "neutral": "config_neutral.json",
}

RUNNER_ALGOS = ["minimax", "expectimax"]     # rows of the 2 x 2
CHASER_ALGOS = ["minimax", "expectimax"]     # columns of the 2 x 2

GAMES = 30          # games per cell (the course asks for at least 30)
DEPTH = 2           # search depth, in plies, for the 2 x 2 games
MAX_ROUNDS = 50     # shared round limit, so outcomes are comparable across maps
NODE_DEPTH = 4      # deepest search of the node-count sweep

NEG_INF, POS_INF = float("-inf"), float("inf")

# Figures: one colour per variant, recessive text and grid (same palette as the search lens)
COLOR_MINIMAX = "#257de0"
COLOR_ALPHABETA = "#7fb3eb"
COLOR_EXPECTIMAX = "#d98a1f"
COLOR_EXPECTIMAX_AB = "#f0c98a"
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"


# =============================================================================
# Output helpers (same conventions as experiment_search.py)
# =============================================================================
def markdown_table(df: pd.DataFrame) -> str:
    """A pandas DataFrame as a Markdown table (pandas' to_markdown needs an extra library)."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *rows]) + "\n"


def save_table(df: pd.DataFrame, out: pathlib.Path, name: str) -> None:
    """Write `name`.csv and `name`.md into the output folder."""
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(markdown_table(df), encoding="utf-8")
    print(f"  wrote {name}.csv / .md")


def save_figure(fig, out: pathlib.Path, name: str) -> None:
    """Write `name`.png, with no 'Software' metadata so the file does not depend on the
    matplotlib version."""
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"  wrote {name}.png")


# =============================================================================
# Playing one game with two chosen algorithms
# =============================================================================
def _act(algorithm: str, problem: GameProblem, state, depth: int, stats: Stats):
    """One decision by `algorithm` from `state`, using the pruned variant of the same
    algorithm (alpha-beta / expectimax-alpha-beta). Pruning is exact, so the move is the
    same as the plain version, just cheaper."""
    if algorithm == "minimax":
        return alpha_beta(problem, state, depth, NEG_INF, POS_INF, stats)
    if algorithm == "expectimax":
        return expectimax_alpha_beta(problem, state, depth, NEG_INF, POS_INF, stats)
    raise ValueError(f"unknown algorithm {algorithm!r}")


def classify(problem: GameProblem, state) -> str:
    """Who won: RUN if any runner finished, CHAS if every runner is out, else DRAW
    (the round limit ran out with a runner still free)."""
    finished = bin(state.finished).count("1")
    eliminated = bin(state.eliminated).count("1")
    if finished > 0:
        return "RUN"
    if state.num_runners > 0 and eliminated == state.num_runners:
        return "CHAS"
    return "DRAW"


def play_game(problem: GameProblem, runner_algo: str, chaser_algo: str,
              seed: int, depth: int) -> tuple[str, int, int]:
    """Play one game: the runner acts with `runner_algo`, the chaser with `chaser_algo`.
    Returns (outcome, runner nodes, chaser nodes)."""
    random.seed(seed)
    state = problem.initial_state()
    runner_nodes = chaser_nodes = 0

    while not problem.terminal_test(state):
        stats = Stats()
        algorithm = runner_algo if state.is_runner_acting else chaser_algo
        _, action = _act(algorithm, problem, state, depth, stats)
        if state.is_runner_acting:
            runner_nodes += stats.nodes
        else:
            chaser_nodes += stats.nodes
        if action is None:
            break
        state = problem.result(state, action)

    return classify(problem, state), runner_nodes, chaser_nodes


def run_2x2(problem: GameProblem, depth: int, games: int) -> pd.DataFrame:
    """Every cell of the 2 x 2, `games` games each, with the same seed sequence in every cell."""
    rows = []
    for runner_algo in RUNNER_ALGOS:
        for chaser_algo in CHASER_ALGOS:
            wins = {"RUN": 0, "CHAS": 0, "DRAW": 0}
            runner_nodes = chaser_nodes = 0
            for i in range(games):
                outcome, rn, cn = play_game(problem, runner_algo, chaser_algo, SEED + i, depth)
                wins[outcome] += 1
                runner_nodes += rn
                chaser_nodes += cn
            rows.append({
                "runner_algorithm": runner_algo,
                "chaser_algorithm": chaser_algo,
                "runner_win_%": round(100 * wins["RUN"] / games, 1),
                "chaser_win_%": round(100 * wins["CHAS"] / games, 1),
                "draw_%": round(100 * wins["DRAW"] / games, 1),
                "avg_runner_nodes": round(runner_nodes / games, 1),
                "avg_chaser_nodes": round(chaser_nodes / games, 1),
            })
    return pd.DataFrame(rows)


# =============================================================================
# Node counts: plain vs pruned, from the initial state
# =============================================================================
def node_study(problem: GameProblem, max_depth: int) -> pd.DataFrame:
    """Nodes expanded from the initial state, depth 1..max_depth, for
      minimax (plain) vs alpha-beta (pruned), and
      expectimax (plain) vs expectimax-alpha-beta (pruned).
    The pruned run must return the same value as the plain one (checked here)."""
    state = problem.initial_state()
    rows = []
    for depth in range(1, max_depth + 1):
        plain_stats = Stats()
        val_mm, _ = minimax(problem, state, depth, plain_stats)
        pruned_stats = Stats()
        val_ab, _ = alpha_beta(problem, state, depth, NEG_INF, POS_INF, pruned_stats)
        assert val_mm == val_ab, f"alpha-beta changed the value at depth {depth}"
        rows.append(_node_row(depth, "minimax", "plain", plain_stats.nodes, None))
        rows.append(_node_row(depth, "minimax", "alpha-beta", pruned_stats.nodes, plain_stats.nodes))

        random.seed(SEED)
        plain_stats = Stats()
        val_em, _ = expectimax(problem, state, depth, plain_stats)
        random.seed(SEED)
        pruned_stats = Stats()
        val_eb, _ = expectimax_alpha_beta(problem, state, depth, NEG_INF, POS_INF, pruned_stats)
        assert abs(val_em - val_eb) < 1e-6, f"pruned expectimax changed the value at depth {depth}"
        rows.append(_node_row(depth, "expectimax", "plain", plain_stats.nodes, None))
        rows.append(_node_row(depth, "expectimax", "expectimax-alpha-beta",
                              pruned_stats.nodes, plain_stats.nodes))
    return pd.DataFrame(rows)


def _node_row(depth: int, algorithm: str, variant: str, nodes: int, plain_nodes: int | None) -> dict:
    reduction = "" if plain_nodes is None else f"{1 - nodes / plain_nodes:.1%}"
    return {"depth": depth, "algorithm": algorithm, "variant": variant,
            "nodes": nodes, "reduction_vs_plain": reduction}


# =============================================================================
# Figures
# =============================================================================
def plot_outcomes(outcomes: dict[str, pd.DataFrame], out: pathlib.Path) -> None:
    """One heat-map per map: the runner-win rate of every cell of the 2 x 2."""
    fig, axes = plt.subplots(1, len(outcomes), figsize=(4.4 * len(outcomes), 4.2))
    for ax, (name, df) in zip(np.atleast_1d(axes), outcomes.items()):
        grid = np.zeros((len(RUNNER_ALGOS), len(CHASER_ALGOS)))
        for _, row in df.iterrows():
            r = RUNNER_ALGOS.index(row["runner_algorithm"])
            c = CHASER_ALGOS.index(row["chaser_algorithm"])
            grid[r, c] = row["runner_win_%"]
        ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100)
        for r in range(len(RUNNER_ALGOS)):
            for c in range(len(CHASER_ALGOS)):
                cell = df[(df["runner_algorithm"] == RUNNER_ALGOS[r])
                          & (df["chaser_algorithm"] == CHASER_ALGOS[c])].iloc[0]
                ax.text(c, r, f"{cell['runner_win_%']:.0f}%\nR{cell['runner_win_%']:.0f}"
                               f"/C{cell['chaser_win_%']:.0f}", ha="center", va="center",
                        fontsize=8, color=COLOR_TEXT)
        ax.set_xticks(range(len(CHASER_ALGOS)), CHASER_ALGOS, fontsize=9, color=COLOR_TEXT)
        ax.set_yticks(range(len(RUNNER_ALGOS)), RUNNER_ALGOS, fontsize=9, color=COLOR_TEXT)
        ax.set_xlabel("chaser algorithm", fontsize=9, color=COLOR_MUTED)
        ax.set_title(name, fontsize=11, color=COLOR_TEXT, loc="left")
    fig.suptitle("Game 2 x 2: runner-win % (colour) per map", x=0.01, ha="left",
                 fontsize=12, color=COLOR_TEXT)
    fig.tight_layout()
    save_figure(fig, out, "game_2x2_outcomes")


def plot_nodes(nodes: dict[str, pd.DataFrame], out: pathlib.Path) -> None:
    """Grouped bars of the nodes expanded at the deepest swept depth, one group per map."""
    depth = max(df["depth"].max() for df in nodes.values())
    variants = [("minimax", "plain"), ("minimax", "alpha-beta"),
                ("expectimax", "plain"), ("expectimax", "expectimax-alpha-beta")]
    labels = ["minimax", "alpha-beta", "expectimax", "expectimax-alpha-beta"]
    colors = [COLOR_MINIMAX, COLOR_ALPHABETA, COLOR_EXPECTIMAX, COLOR_EXPECTIMAX_AB]

    fig, ax = plt.subplots(figsize=(1.9 * len(variants) * 0.9 + 3, 5))
    width = 0.8 / len(variants)
    x = np.arange(len(nodes))
    for k, ((algo, variant), label, color) in enumerate(zip(variants, labels, colors)):
        values = []
        for df in nodes.values():
            row = df[(df["depth"] == depth) & (df["algorithm"] == algo) & (df["variant"] == variant)]
            values.append(int(row["nodes"].iloc[0]))
        ax.bar(x + k * width, values, width, label=label, color=color)
    ax.set_xticks(x + width * (len(variants) - 1) / 2, list(nodes), fontsize=10, color=COLOR_TEXT)
    ax.set_ylabel(f"nodes expanded (depth {depth})", fontsize=9, color=COLOR_MUTED)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Game: minimax vs alpha-beta node counts", x=0.01, ha="left",
                 fontsize=12, color=COLOR_TEXT)
    fig.tight_layout()
    save_figure(fig, out, "game_node_counts")


# =============================================================================
# Driver
# =============================================================================
def game_experiments(out: pathlib.Path, depth: int, games: int, max_rounds: int,
                     only: list[str] | None = None) -> None:
    print("game")
    outcomes, nodes, summary_rows = {}, {}, []
    for name, config in MAPS.items():
        if only and name not in only:
            continue
        print(f" {name} ({config})")
        world, runners, chasers = rules.load_config(str(CONFIGS / config))
        problem = GameProblem(world, runners, chasers, max_rounds=max_rounds)

        start = time.perf_counter()
        table = run_2x2(problem, depth, games)
        save_table(table, out, f"game_2x2_{name}")
        outcomes[name] = table
        print(f"   30x4 games in {time.perf_counter() - start:.1f}s")

        nodes[name] = node_study(problem, NODE_DEPTH)

        # Headline line: the most-optimal cell (minimax vs minimax) plus runner vs random chaser.
        mm_mm = table[(table["runner_algorithm"] == "minimax")
                      & (table["chaser_algorithm"] == "minimax")].iloc[0]
        vs_random = table[(table["runner_algorithm"] == "minimax")
                          & (table["chaser_algorithm"] == "expectimax")].iloc[0]
        summary_rows.append({
            "map": name,
            "config": config,
            "depth": depth,
            "optimal_vs_optimal": _outcome_label(mm_mm),
            "runner_win_%_vs_random_chaser": vs_random["runner_win_%"],
        })

    if not outcomes:
        return

    save_table(pd.concat([df.assign(map=name) for name, df in nodes.items()], ignore_index=True)
               .loc[:, ["map", "depth", "algorithm", "variant", "nodes", "reduction_vs_plain"]],
               out, "game_node_counts")
    save_table(pd.DataFrame(summary_rows), out, "game_summary")
    plot_outcomes(outcomes, out)
    plot_nodes(nodes, out)


def _outcome_label(row: pd.Series) -> str:
    """The single most likely outcome of a cell, from its three rates."""
    best = max(("RUN", row["runner_win_%"]), ("CHAS", row["chaser_win_%"]), ("DRAW", row["draw_%"]),
               key=lambda kv: kv[1])
    return best[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate the game lens tables and figures.")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    parser.add_argument("--depth", type=int, default=DEPTH, help="search depth for the 2 x 2 games")
    parser.add_argument("--games", type=int, default=GAMES, help="games per cell (>= 30 for the report)")
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS, help="shared round limit")
    parser.add_argument("--maps", nargs="*", choices=list(MAPS), help="only these maps (default: all)")
    args = parser.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    game_experiments(out, args.depth, args.games, args.max_rounds, args.maps)
    print(f"done: results in {out.resolve()}")


if __name__ == "__main__":
    main()
