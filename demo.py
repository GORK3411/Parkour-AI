"""Demo script: run one lens from the command line and show the result step by step in a web page.

Pipeline (see "Parkour AI demo script & viewer design.pdf"):
  1. demo.py reads the flags (one argparse subcommand per lens).
  2. run_search(), run_game() or run_mdp() runs the algorithm and returns the result in the
     COMMON FORMAT below.
  3. write_and_open() puts that data as JSON into viewer_template.html, saves it as demo.html
     and opens it in the browser.
  4. The page draws one frame at a time; Prev / Next move between frames.

The solver side never touches HTML, and the viewer never runs an algorithm: the common format
is the only contract between them.

Common format (every lens returns the same structure):
    {
      "world":   {...},   # drawn the same on every frame (map, heights, pits, goals, obstacles)
      "lens":    "search" | "game" | "mdp",
      "frames":  [ {"players": [{"id", "team", "pos", "stamina", "mid_turn"}], "label": str, ...} ],
      "stats":   {...},   # values for the whole run (algorithm, cost, nodes expanded, ...)
      "overlay": {...},   # optional, lens-specific drawings (search path, V(s), pi(s))
    }

Example runs:
    python demo.py search --config config.json --algo ucs
    python demo.py search --config config.json --algo astar --heuristic h_admissible_2
    python demo.py search --config config.json --no-open --out run.html
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import webbrowser

import rules
from problems.search.fringes import (
    AStarFringe, GreedyFringe, QueueFringe, StackFringe, UCSFringe,
)
from problems.search.heuristics import Heuristics
from problems.search.search_problem import SearchProblem, checkpoints_from_grid, graph_search
from problems.search.search_state import SearchState

# The template lives next to this script, so the demo works from any working directory.
TEMPLATE = pathlib.Path(__file__).with_name("viewer_template.html")
PLACEHOLDER = "__FRAMES__"   # replaced by the run's JSON in the generated page

# =============================================================================
# Names accepted on the command line
# =============================================================================
# Heuristic name -> method name on problems.search.heuristics.Heuristics.
# Used only by greedy and astar.
HEURISTICS = ["h_admissible_1", "h_admissible_2", "h_admissible_3", "h_inadmissible"]

# Search strategy -> function building a NEW fringe (a fringe keeps the nodes pushed into it,
# so every run needs a fresh one). `h` is the heuristic, ignored by dfs / bfs / ucs.
FRINGES = {
    "dfs":    lambda h: StackFringe(),
    "bfs":    lambda h: QueueFringe(),
    "ucs":    lambda h: UCSFringe(),
    "greedy": lambda h: GreedyFringe(h),
    "astar":  lambda h: AStarFringe(h),
}

# PLACEHOLDER until the game lens exists: names of the evaluation functions for --eval.
EVALS = ["distance"]


# =============================================================================
# Common format helpers
# =============================================================================
def world_to_dict(world: rules.World) -> dict:
    """The map in drawable form: everything the viewer needs, drawn the same on every frame.
    Plain lists and ints only, so json.dumps works (numpy arrays are not JSON)."""
    n, m = world.shape
    cells = [(r, c) for r in range(n) for c in range(m)]
    return {
        "rows": n,
        "cols": m,
        "grid": world.grid.tolist(),
        "heights": world.heights.tolist(),
        "h_edges": world.h_edges.tolist(),
        "v_edges": world.v_edges.tolist(),
        "pits": [list(cell) for cell in cells if rules.is_pit(world, cell)],
        "goals": [list(cell) for cell in cells if rules.is_goal_cell(world, cell)],
        "slippery": [list(cell) for cell in cells if rules.is_slippery(world, cell)],
    }


def player_to_dict(pid: int, team: str, pstate) -> dict:
    """One player in drawable form."""
    return {
        "id": pid,
        "team": team,
        "pos": list(pstate.pos),
        "stamina": pstate.stamina,
        "mid_turn": pstate.mid_turn,
    }


def action_to_str(action: rules.Action) -> str:
    """E.g. 'WALK -> (2,1)' or 'REST'."""
    name = action.kind.name
    if action.dest is None:
        return name
    return f"{name} -> ({action.dest[0]},{action.dest[1]})"


# =============================================================================
# Search lens
# =============================================================================
def search_players(state: SearchState) -> list[dict]:
    """Every runner of a search state, in drawable form."""
    return [player_to_dict(r, "runner", p) for r, p in enumerate(state.runners)]


def path_to_frames(node, checkpoints) -> list[dict]:
    """Follow the parents back from the goal node, then reverse (start -> goal).
    n actions give n + 1 frames; frame i shows the action that led to it."""
    path = []
    while node is not None:
        path.append(node)
        node = node.parent
    path.reverse()

    frames = []
    for i, n in enumerate(path):
        if n.action is None:
            label = f"Start | cost {n.g}"
        else:
            mover = path[i - 1].state.acting          # the runner who did this action
            label = f"Step {i}: runner {mover} {action_to_str(n.action)} | cost {n.g}"
        done = [list(c) for k, c in enumerate(checkpoints) if n.state.is_done(k)]
        frames.append({"players": search_players(n.state), "label": label,
                       "acting": n.state.acting, "done": done})
    return frames


def run_search(params: dict) -> dict:
    """Run one search strategy on the config and return the common format."""
    world, runners, _ = rules.load_config(params["config"])
    checkpoints = checkpoints_from_grid(world)
    problem = SearchProblem(world, runners, checkpoints)

    h = getattr(Heuristics(problem), params["heuristic"])
    fringe = FRINGES[params["algo"]](h)
    node, expanded = graph_search(problem, fringe)

    stats = {"algo": params["algo"], "expanded": expanded, "found": node is not None}
    if params["algo"] in ("greedy", "astar"):
        stats["heuristic"] = params["heuristic"]

    data = {"world": world_to_dict(world), "lens": "search", "stats": stats,
            "checkpoints": [list(c) for c in checkpoints]}
    if node is None:                                   # no solution: the viewer says so
        data["frames"] = []
        return data

    stats["cost"] = node.g
    data["frames"] = path_to_frames(node, checkpoints)
    # Overlay: the cells visited, in order, per runner (drawn as a line on the map).
    data["overlay"] = {"path": {str(r): [f["players"][r]["pos"] for f in data["frames"]]
                                for r in range(len(runners))}}
    return data


# =============================================================================
# Game and MDP lenses (not written yet)
# =============================================================================
def run_game(params: dict) -> dict:
    """Play the game out: one minimax / alpha-beta / expectimax search per turn, apply only the
    first action, record a frame. Stops when the state is terminal (finish, all out, max_rounds)."""
    sys.exit("demo.py game: the game lens (problems/game) is not implemented yet.")


def run_mdp(params: dict) -> dict:
    """Solve the MDP with value or policy iteration, then show a rollout of pi (--view rollout)
    or one frame every k iterations (--view iterations)."""
    sys.exit("demo.py mdp: the MDP lens (problems/mdp) is not implemented yet.")


RUNNERS = {"search": run_search, "game": run_game, "mdp": run_mdp}


# =============================================================================
# Page output
# =============================================================================
def write_and_open(data: dict, out: str = "demo.html", open_browser: bool = True) -> pathlib.Path:
    """Insert the data as JSON into the viewer template, save it as `out`, open it.
    The JSON is embedded (not a separate file) because a page opened from file:// can't load
    a local JSON file without a server."""
    if not TEMPLATE.exists():
        sys.exit(f"Viewer template not found: {TEMPLATE}")
    html = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in html:
        sys.exit(f"{TEMPLATE.name} has no {PLACEHOLDER} placeholder")
    html = html.replace(PLACEHOLDER, json.dumps(data))

    path = pathlib.Path(out)
    path.write_text(html, encoding="utf-8")
    print(f"Wrote {path.resolve()}")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path


def print_summary(data: dict) -> None:
    """One line of stats in the terminal, so the run is readable without the page."""
    stats = ", ".join(f"{k}={v}" for k, v in data["stats"].items())
    print(f"[{data['lens']}] {stats} | {len(data['frames'])} frame(s)")


# =============================================================================
# Command line
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    """One subcommand per lens; each lens accepts only its own flags, so argparse rejects a
    flag that doesn't belong (e.g. --depth on search)."""
    p = argparse.ArgumentParser(prog="demo.py", description="Run one lens and view it step by step.")
    sub = p.add_subparsers(dest="lens", required=True)

    def common(sp):
        sp.add_argument("--config", required=True, help="map and rules file (JSON)")
        sp.add_argument("--out", default="demo.html", help="where the page is written")
        sp.add_argument("--no-open", action="store_true", help="write the page without opening the browser")

    # Search: deterministic, so no --seed.
    s = sub.add_parser("search", help="DFS, BFS, UCS, greedy or A*")
    common(s)
    s.add_argument("--algo", choices=list(FRINGES), default="astar", help="search strategy")
    s.add_argument("--heuristic", choices=HEURISTICS, default="h_admissible_2",
                   help="heuristic, used only by greedy and astar")

    g = sub.add_parser("game", help="runners vs chasers")
    common(g)
    g.add_argument("--algo", choices=["minimax", "alphabeta", "expectimax"], default="alphabeta",
                   help="algorithm used for every move")
    g.add_argument("--depth", type=int, default=4, help="lookahead in plies, for each move")
    g.add_argument("--eval", choices=EVALS, default="distance",
                   help="evaluation function for states cut off at the depth limit")
    g.add_argument("--max-rounds", type=int, help="overrides the config's max_rounds")
    g.add_argument("--seed", type=int, default=0, help="RNG seed for sampling outcomes")

    m = sub.add_parser("mdp", help="value or policy iteration")
    common(m)
    m.add_argument("--algo", choices=["vi", "pi"], default="vi", help="value or policy iteration")
    m.add_argument("--gamma", type=float, default=0.9, help="discount factor")
    m.add_argument("--theta", type=float, default=1e-6, help="convergence threshold")
    m.add_argument("--max-iter", type=int, default=1000, help="safety cap on iterations")
    m.add_argument("--view", choices=["rollout", "iterations"], default="rollout",
                   help="what the frames show")
    m.add_argument("--every", type=int, default=10, help="with iterations: one frame every k iterations")
    m.add_argument("--max-steps", type=int, default=50, help="with rollout: length cap")
    m.add_argument("--seed", type=int, default=0, help="RNG seed for the rollout outcomes")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data = RUNNERS[args.lens](vars(args))       # vars(args): the flags as a plain dict
    print_summary(data)
    write_and_open(data, args.out, not args.no_open)


if __name__ == "__main__":
    main()
