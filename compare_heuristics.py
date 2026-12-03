"""Compare the search heuristics: A* with each heuristic, plus UCS as the baseline.

For every config file, prints one row per algorithm: states expanded, path cost found
(turns), runtime, and whether that cost equals the UCS cost. UCS is optimal, so an
admissible (and consistent) heuristic must give the same cost.

Checkpoints: every goal cell (-1 in grid), the current placeholder (checkpoints_from_grid).

Usage, from the repository root:
    python compare_heuristics.py
    python compare_heuristics.py --configs config.json search_small.json
"""
from __future__ import annotations

import argparse
import time

import rules
from problems.search.fringes import AStarFringe, Fringe, UCSFringe
from problems.search.heuristics import Heuristics, reachable_states
from problems.search.search_problem import SearchProblem, checkpoints_from_grid, graph_search

DEFAULT_CONFIGS = ["config.json", "config_complex.json"]
HEURISTICS = ["h_admissible_1", "h_admissible_2", "h_admissible_3", "h_admissible_4",
              "h_inadmissible"]


def timed_search(problem: SearchProblem, fringe: Fringe) -> tuple[int | None, int, float]:
    """Run graph_search with `fringe`. Returns (path cost or None, states expanded, time in ms)."""
    start = time.perf_counter()
    goal, expanded = graph_search(problem, fringe)
    ms = (time.perf_counter() - start) * 1000
    return (goal.g if goal is not None else None), expanded, ms


def compare(config_path: str) -> None:
    """Print the comparison table for one config file."""
    world, runners, _ = rules.load_config(config_path)
    problem = SearchProblem(world, runners, checkpoints_from_grid(world))
    hs = Heuristics(problem)
    n, m = world.shape
    print(f"\n{config_path}: {n} x {m} map, {len(runners)} runner(s), "
          f"{len(problem.checkpoints)} checkpoint(s), "
          f"{len(reachable_states(problem)):,} reachable states")

    # h_admissible_4's tables are built once, here, so that their cost is shown on its own
    # line and not hidden in (or left out of) the A* time below.
    pre = hs.precompute_turn_tables()
    print(f"  h_admissible_4 precomputation: {pre['time_ms']:.1f} ms, {pre['tables']} table(s), "
          f"{pre['one_turn_edges']:,} one-turn edges, "
          f"{pre['bfs_cells_visited']:,} cells visited by the BFS")

    # A new fringe for every run: a fringe keeps the nodes pushed into it.
    rows = [("UCS", *timed_search(problem, UCSFringe()))]
    for name in HEURISTICS:
        rows.append((f"A* {name}", *timed_search(problem, AStarFringe(getattr(hs, name)))))

    ucs_cost = rows[0][1]
    print(f"  {'algorithm':<19} {'expanded':>9} {'cost':>5} {'time (ms)':>10}  same cost as UCS")
    for name, cost, expanded, ms in rows:
        same = "-" if name == "UCS" else ("yes" if cost == ucs_cost else "NO")
        print(f"  {name:<19} {expanded:>9,} {str(cost):>5} {ms:>10.1f}  {same}")


def main() -> None:
    parser = argparse.ArgumentParser(description="A* with each search heuristic vs UCS.")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                        help=f"config files to compare on (default: {' '.join(DEFAULT_CONFIGS)})")
    args = parser.parse_args()
    for path in args.configs:
        compare(path)


if __name__ == "__main__":
    main()
