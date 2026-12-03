"""Experiments: regenerate every table and figure of the report, from scratch.

Fixed configs and fixed seeds, so every run gives the same output. The only exceptions are the
`time_ms` and `h4_precompute_ms` columns (wall-clock time depends on the machine); every other
number is identical.

Everything is written to results/ (created if missing, ignored by git):
  - tables as CSV, plus the same table as Markdown (.md) for pasting into the report;
  - figures as PNG.

Usage, from the repository root:
    python experiments.py                  # every lens
    python experiments.py search           # one lens: search | game | mdp | rl | compare
    python experiments.py search mdp      # several lenses
    python experiments.py --out my_results

Configs: only search_small.json, search_medium.json and search_large.json (the search lens).
The test map tests/configs/search_test.json is never used here, and these maps are never used
by the tests.

Only the search lens exists so far. The game, MDP, RL and cross-lens parts are TODO functions
that print what they will produce once their lens is written.
"""
from __future__ import annotations

import argparse
import heapq
import math
import pathlib
import random
import time
from collections import deque
from itertools import count

import matplotlib
matplotlib.use("Agg")                # draw to files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rules
from problems.search.fringes import (
    AStarFringe, Fringe, GreedyFringe, QueueFringe, StackFringe, UCSFringe,
)
from problems.search.heuristics import Heuristics
from problems.search.search_problem import SearchProblem, checkpoints_from_grid, graph_search
from problems.search.search_state import SearchState

# =============================================================================
# Fixed settings: seeds, configs, sizes. Change them here and only here.
# =============================================================================
SEED = 0             # every random choice in the experiments uses this seed
random.seed(SEED)    # the search lens is deterministic; set anyway for the lenses to come
np.random.seed(SEED)

ROOT = pathlib.Path(__file__).parent
DEFAULT_OUT = "results"

# Search: instance name -> config file (repository root)
SEARCH_INSTANCES = {
    "small": "search_small.json",
    "medium": "search_medium.json",
    "large": "search_large.json",
}
HEURISTICS = ["h_admissible_1", "h_admissible_2", "h_admissible_3", "h_admissible_4",
              "h_inadmissible"]
INADMISSIBLE = "h_inadmissible"

# Game (TODO, used once the game lens exists)
GAMES_PER_CELL = 30  # the brief asks for at least 30 games per cell of the 2 x 2 experiment

# Figures: one colour for A*, a neutral grey for the other strategies, recessive text and grid
COLOR_ASTAR = "#257de0"
COLOR_OTHER = "#b4b4b4"
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"


# =============================================================================
# Output helpers
# =============================================================================
def markdown_table(df: pd.DataFrame) -> str:
    """A pandas DataFrame as a Markdown table (pandas' own to_markdown needs an extra library)."""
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
    """Write `name`.png. No 'Software' metadata, so the file does not depend on the
    matplotlib version."""
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"  wrote {name}.png")


# =============================================================================
# Search lens
# =============================================================================
class MeasuredFringe(Fringe):
    """Wraps any fringe and records its largest size. The search itself is unchanged:
    every call goes straight to the wrapped fringe.
    The size counts every node pushed and not popped yet, including duplicates of a state
    that graph_search will skip when popped (it checks the closed set on removal)."""

    def __init__(self, inner: Fringe):
        self.inner = inner
        self.size = 0
        self.max_size = 0

    def push(self, node) -> None:
        self.inner.push(node)
        self.size += 1
        self.max_size = max(self.max_size, self.size)

    def pop(self):
        self.size -= 1
        return self.inner.pop()

    def is_empty(self) -> bool:
        return self.inner.is_empty()


def load_search_problem(config: str) -> SearchProblem:
    world, runners, _ = rules.load_config(str(ROOT / config))
    return SearchProblem(world, runners, checkpoints_from_grid(world))


def strategies(hs: Heuristics) -> list[tuple[str, str, Fringe]]:
    """(algorithm, heuristic, fresh fringe) for every run: DFS, BFS, UCS, then greedy and A*
    with each heuristic. A new fringe per run, because a fringe keeps the nodes pushed into it."""
    runs = [("DFS", "-", StackFringe()), ("BFS", "-", QueueFringe()), ("UCS", "-", UCSFringe())]
    runs += [("greedy", h, GreedyFringe(getattr(hs, h))) for h in HEURISTICS]
    runs += [("A*", h, AStarFringe(getattr(hs, h))) for h in HEURISTICS]
    return runs


def run_algorithms(problem: SearchProblem, hs: Heuristics) -> pd.DataFrame:
    """One row per strategy: path cost (turns), optimal or not, nodes expanded,
    max frontier size, number of actions in the plan, time.
    h_admissible_4's tables must already be built (hs.precompute_turn_tables()), so that no
    run's time_ms includes the precomputation: it is reported on its own in search_instances."""
    rows = []
    for algorithm, heuristic, fringe in strategies(hs):
        measured = MeasuredFringe(fringe)
        start = time.perf_counter()
        goal, expanded = graph_search(problem, measured)
        ms = (time.perf_counter() - start) * 1000
        rows.append({
            "algorithm": algorithm,
            "heuristic": heuristic,
            "cost": goal.g if goal is not None else None,
            "expanded": expanded,
            "max_frontier": measured.max_size,
            "actions": len(goal.path()) if goal is not None else None,
            "time_ms": round(ms, 1),
        })
    df = pd.DataFrame(rows)
    ucs_cost = df.loc[df["algorithm"] == "UCS", "cost"].iloc[0]   # UCS is optimal
    df.insert(3, "optimal", np.where(df["cost"] == ucs_cost, "yes", "no"))
    return df


def state_graph(problem: SearchProblem):
    """Every reachable state and every edge between them, by breadth-first search from the
    start (the same states as heuristics.reachable_states: goals are listed, not expanded).
    Returns (states, edges) with edges = [(s, cost, s'), ...]."""
    start = problem.initial_state()
    states, seen, queue, edges = [start], {start}, deque([start]), []
    while queue:
        state = queue.popleft()
        if problem.goal_test(state):
            continue
        for action in problem.actions(state):
            child = problem.result(state, action)
            edges.append((state, problem.cost(state, action, child), child))
            if child not in seen:
                seen.add(child)
                states.append(child)
                queue.append(child)
    return states, edges


def costs_to_goal(problem: SearchProblem, states: list, edges: list) -> dict:
    """h*(s), the optimal cost from s to a goal, for EVERY reachable state at once:
    Dijkstra backwards from all the goals over the reversed edges (costs are 0 or 1).
    math.inf for a state that cannot reach a goal.
    Much faster than heuristics.true_cost (one UCS per state) on the large maps."""
    reverse = {s: [] for s in states}               # s' -> [(cost, s), ...]
    for s, c, child in edges:
        reverse[child].append((c, s))

    h_star = {s: math.inf for s in states}
    tie = count()                                    # states cannot be compared: tie-breaker
    heap = []
    for s in states:
        if problem.goal_test(s):
            h_star[s] = 0
            heapq.heappush(heap, (0, next(tie), s))
    while heap:
        d, _, s = heapq.heappop(heap)
        if d > h_star[s]:
            continue                                 # an older, longer entry
        for c, parent in reverse[s]:
            if d + c < h_star[parent]:
                h_star[parent] = d + c
                heapq.heappush(heap, (d + c, next(tie), parent))
    return h_star


def state_space_size(problem: SearchProblem) -> int:
    """Upper bound from the state definition:
    prod over runners of (n*m * (max_stamina + 1)), x R acting runners, x 2 mid-turn, x 2^C."""
    n, m = problem.world.shape
    per_runner = math.prod(n * m * (p.max_stamina + 1) for p in problem.players)
    return per_runner * len(problem.players) * 2 * 2 ** len(problem.checkpoints)


def describe(state: SearchState, problem: SearchProblem) -> str:
    """A state in words, e.g. 'R1 (0, 0) stamina 5; done 0/2; R1 to act'."""
    runners = ", ".join(
        f"R{r + 1} {p.pos} stamina {p.stamina}" + (" mid-chain" if p.mid_turn else "")
        for r, p in enumerate(state.runners))
    done = sum(state.is_done(i) for i in range(len(problem.checkpoints)))
    return f"{runners}; done {done}/{len(problem.checkpoints)}; R{state.acting + 1} to act"


def heuristic_checks(problem: SearchProblem, states: list, edges: list, h_star: dict):
    """Admissibility and consistency of every heuristic, on every reachable state and edge.
    Returns (checks table, worst over-estimate of each heuristic as (state, h, h*) or None)."""
    hs = Heuristics(problem)
    rows, worst = [], {}
    for name in HEURISTICS:
        h = {s: getattr(hs, name)(s) for s in states}
        over = [(s, h[s], h_star[s]) for s in states if h[s] > h_star[s]]
        inconsistent = sum(1 for s, c, child in edges if h[s] > c + h[child])
        worst[name] = max(over, key=lambda v: v[1] - v[2]) if over else None
        rows.append({
            "heuristic": name,
            "states_checked": len(states),
            "edges_checked": len(edges),
            "over_estimates": len(over),
            "worst_over_estimate": (worst[name][1] - worst[name][2]) if over else 0,
            "inconsistent_edges": inconsistent,
            "admissible": "yes" if not over else "no",
            "consistent": "yes" if not inconsistent else "no",
        })
    return pd.DataFrame(rows), worst


def plot_expanded(results: dict[str, pd.DataFrame], out: pathlib.Path) -> None:
    """Nodes expanded by every strategy, one panel per instance (each with its own scale).
    A* bars in colour, the other strategies in grey, so UCS vs A* is easy to compare."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5.2), sharey=True)
    for ax, (instance, df) in zip(np.atleast_1d(axes), results.items()):
        labels = [a if h == "-" else f"{a} ({h})" for a, h in zip(df["algorithm"], df["heuristic"])]
        colors = [COLOR_ASTAR if a == "A*" else COLOR_OTHER for a in df["algorithm"]]
        y = np.arange(len(df))[::-1]                       # first strategy at the top
        ax.barh(y, df["expanded"], color=colors, height=0.7)
        for yi, value in zip(y, df["expanded"]):
            ax.text(value, yi, f" {value:,}", va="center", fontsize=8, color=COLOR_TEXT)
        ax.set_yticks(y, labels, fontsize=9, color=COLOR_TEXT)
        ax.set_title(f"{instance}", fontsize=11, color=COLOR_TEXT, loc="left")
        ax.set_xlabel("nodes expanded", fontsize=9, color=COLOR_MUTED)
        ax.set_xlim(0, df["expanded"].max() * 1.25)        # room for the value labels
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8, colors=COLOR_MUTED)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(COLOR_MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_ASTAR),
               plt.Rectangle((0, 0), 1, 1, color=COLOR_OTHER)]
    fig.legend(handles, ["A*", "other strategies"], loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Search: nodes expanded per strategy", x=0.01, ha="left", fontsize=12, color=COLOR_TEXT)
    fig.tight_layout()
    save_figure(fig, out, "search_expanded")


def search_experiments(out: pathlib.Path) -> None:
    """Search lens. For each instance (small, medium, large):
      search_<instance>_algorithms        cost, expanded, max frontier, time of every strategy
      search_<instance>_heuristic_checks  admissibility / consistency of every heuristic,
                                          checked on every reachable state and edge
    Over all instances:
      search_instances                    map size, state-space bound, reachable states,
                                          nodes expanded by UCS vs the best admissible A*,
                                          h_admissible_4's precomputation (time, edges,
                                          cells visited by the BFS)
      search_inadmissible_counterexamples states where h_inadmissible > h*, with the values
      search_expanded.png                 nodes expanded per strategy and instance
    """
    print("search")
    instance_rows, counterexample_rows, results = [], [], {}
    for instance, config in SEARCH_INSTANCES.items():
        print(f" {instance} ({config})")
        problem = load_search_problem(config)

        hs = Heuristics(problem)
        precompute = hs.precompute_turn_tables()   # h_admissible_4's tables, timed on their own
        algorithms = run_algorithms(problem, hs)
        save_table(algorithms, out, f"search_{instance}_algorithms")
        results[instance] = algorithms

        states, edges = state_graph(problem)
        h_star = costs_to_goal(problem, states, edges)
        checks, worst = heuristic_checks(problem, states, edges, h_star)
        save_table(checks, out, f"search_{instance}_heuristic_checks")

        # Counterexamples for the inadmissible heuristic: the start state (if it over-estimates
        # there) and the state where it over-estimates the most.
        h_bad = getattr(Heuristics(problem), INADMISSIBLE)
        start = problem.initial_state()
        cases = [("start state", start, h_bad(start), h_star[start])]
        if worst[INADMISSIBLE] is not None:
            cases.append(("largest over-estimate", *worst[INADMISSIBLE]))
        for case, state, h, true in cases:
            counterexample_rows.append({
                "instance": instance, "case": case, "state": describe(state, problem),
                "h_inadmissible": h, "h_star": true, "over_estimate": "yes" if h > true else "no",
            })

        ucs = algorithms[algorithms["algorithm"] == "UCS"].iloc[0]
        admissible_astar = algorithms[(algorithms["algorithm"] == "A*")
                                      & (algorithms["heuristic"] != INADMISSIBLE)]
        best = admissible_astar.loc[admissible_astar["expanded"].idxmin()]
        n, m = problem.world.shape
        instance_rows.append({
            "instance": instance,
            "config": config,
            "map": f"{n} x {m}",
            "runners": len(problem.players),
            "checkpoints": len(problem.checkpoints),
            "state_space_bound": state_space_size(problem),
            "reachable_states": len(states),
            "optimal_cost": ucs["cost"],
            "ucs_expanded": ucs["expanded"],
            "best_astar": best["heuristic"],
            "best_astar_expanded": best["expanded"],
            "astar_saving": f"{1 - best['expanded'] / ucs['expanded']:.1%}",
            "h4_precompute_ms": round(precompute["time_ms"], 1),
            "h4_one_turn_edges": precompute["one_turn_edges"],
            "h4_bfs_cells_visited": precompute["bfs_cells_visited"],
        })

    save_table(pd.DataFrame(instance_rows), out, "search_instances")
    save_table(pd.DataFrame(counterexample_rows), out, "search_inadmissible_counterexamples")
    plot_expanded(results, out)


# =============================================================================
# Lenses not written yet
# =============================================================================
def game_experiments(out: pathlib.Path) -> None:
    """TODO (game lens not implemented yet). Will write:
      game_2x2.csv / .md      win rate of our runner agent in each cell of
                              {agent assumes optimal, assumes random opponent}
                              x {opponent is optimal, is random}, GAMES_PER_CELL games per cell,
                              opponent moves sampled with a numpy Generator seeded with SEED
      game_node_counts.csv    nodes expanded by minimax vs alpha-beta, per depth
      game_node_counts.png    the same as a figure
    """
    print("game: TODO, the game lens (problems/game) is not implemented yet; nothing written")


def mdp_experiments(out: pathlib.Path) -> None:
    """TODO (MDP lens not implemented yet). Will write:
      mdp_convergence.png       max |V_k+1 - V_k| per iteration for VI, policy changes per
                                iteration for PI
      mdp_policy.png            the optimal policy drawn on the map
      mdp_sweep_<param>.csv/png a sweep of at least one parameter (noise, living reward, gamma)
      mdp_plan_vs_policy.csv    the search plan executed in the stochastic world vs the MDP policy,
                                success rate and mean turns over seeded episodes
    """
    print("mdp: TODO, the MDP lens (problems/mdp) is not implemented yet; nothing written")


def rl_experiments(out: pathlib.Path) -> None:
    """TODO (RL lens, bonus, not implemented yet). Will write:
      rl_learning_curve.png     return per episode (moving average) of Q-learning, seeded
      rl_vs_vi.csv              Q-learning greedy policy vs value-iteration policy: agreement,
                                success rate, mean turns
    """
    print("rl: TODO, the RL lens is not implemented yet; nothing written")


def compare_experiments(out: pathlib.Path) -> None:
    """TODO (needs the game and MDP lenses). Will write:
      compare_lenses.csv / .md  what search, game, MDP (and RL) decide in the same situation,
                                side by side, and what each one misses
    """
    print("compare: TODO, needs the game and MDP lenses; nothing written")


LENSES = {
    "search": search_experiments,
    "game": game_experiments,
    "mdp": mdp_experiments,
    "rl": rl_experiments,
    "compare": compare_experiments,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate every table and figure of the report.")
    # No `choices=` here: with nargs="*" some Python versions reject the empty list.
    parser.add_argument("lenses", nargs="*", metavar="lens",
                        help=f"lenses to run, among {', '.join(LENSES)} (default: all of them)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    args = parser.parse_args(argv)
    unknown = [lens for lens in args.lenses if lens not in LENSES]
    if unknown:
        parser.error(f"unknown lens {', '.join(unknown)}; choose from {', '.join(LENSES)}")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for lens in args.lenses or list(LENSES):
        LENSES[lens](out)
    print(f"done: results in {out.resolve()}")


if __name__ == "__main__":
    main()
