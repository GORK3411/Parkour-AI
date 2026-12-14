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
      "world": {                      # drawn the same on every frame
        "rows", "cols",
        "heights":   n x m ints,
        "pits":      [[r, c], ...],
        "goals":     [[r, c], ...],          # checkpoints / finish / MDP goal
        "slippery":  [[r, c, p], ...],       # p = probability that a move onto the cell succeeds
        "obstacles": [{"a": [r, c], "b": [r, c], "kind": "low_wall" | "bars"}, ...],
      },
      "lens":   "search" | "game" | "mdp",
      "frames": [{
        "players": [{"id", "name", "team", "pos", "stamina", "max_stamina", "chain"}],
        "label":   "R1 · WALK → (4,1) | cost 1",
        "action":  {"player": "R1", "kind": "WALK", "dest": [4, 1] or None},  # absent on frame 0
        "cost":    path cost so far,
        "done":    [[r, c], ...],            # search only: checkpoints done so far
      }, ...],
      "stats":   {...},   # values for the whole run (algorithm, cost, nodes expanded, ...)
      "overlay": {...},   # optional, lens-specific drawings (V(s), pi(s))
    }
The viewer draws each runner's path itself from the frames, so search needs no overlay.

Example runs:
    python demo.py search --config experiments/configs/config.json --algo ucs
    python demo.py search --config experiments/configs/config.json --algo astar --heuristic h_admissible_2
    python demo.py search --config experiments/configs/config.json --no-open --out run.html
    python demo.py mdp --config experiments/configs/config.json --algo pi --gamma 0.95 --seed 1
    python demo.py mdp --config experiments/configs/config.json --view iterations --every 2
    python demo.py mdp --config experiments/configs/mdp_cliff.json --living-reward -3 --noise 0.5
    python demo.py mdp --config experiments/configs/mdp_cliff.json --living-rewards -3 -1 -0.2   # switch in the page
    python demo.py rl --config experiments/configs/mdp_cliff.json             # Q-learning, then the learned policy
    python demo.py rl --config experiments/configs/mdp_cliff.json --step-size constant --alpha 0.1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import webbrowser

import numpy as np

import rules
from problems.search.fringes import (
    AStarFringe, GreedyFringe, QueueFringe, StackFringe, UCSFringe,
)
from problems.search.heuristics import Heuristics
from problems.search.search_problem import SearchProblem, checkpoints_from_grid, graph_search
from problems.search.search_state import SearchState
from problems.game.game_problem import GameProblem
from problems.game.game_state import GameState
from problems.game.adversarial import minimax, alpha_beta, expectimax, expectimax_alpha_beta, Stats
from problems.mdp import (
    DEAD, GOAL, LOSE_TURN, MDPState, load_mdp, policy_iteration, simulate_policy, value_iteration,
)
from problems.rl import (
    check_settings, greedy_policy, load_env, load_rl_settings, optimal_policy, regret, train, values,
)
from player import PlayerState

# The template lives next to this script, so the demo works from any working directory.
TEMPLATE = pathlib.Path(__file__).with_name("viewer_template.html")
PLACEHOLDER = "__FRAMES__"   # replaced by the run's JSON in the generated page

# =============================================================================
# Names accepted on the command line
# =============================================================================
# Heuristic name -> method name on problems.search.heuristics.Heuristics.
# Used only by greedy and astar.
HEURISTICS = ["h_admissible_1", "h_admissible_2", "h_admissible_3",
              "h_inadmissible"]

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
# Edge value in h_edges / v_edges -> obstacle name read by the viewer (0 = nothing, not drawn).
EDGE_KINDS = {rules.world.LOW_WALL: "low_wall", rules.world.BARS: "bars"}


def cell(pos) -> list[int]:
    """A position as a JSON list of plain ints (numpy ints are not JSON)."""
    return [int(pos[0]), int(pos[1])]


def obstacles_to_list(world: rules.World) -> list[dict]:
    """Every low wall and bars as an edge between two cells, read from h_edges and v_edges.
    h_edges[r][c] is the edge (r,c)-(r,c+1); v_edges[r][c] is the edge (r,c)-(r+1,c)."""
    obstacles = []
    for (r, c), value in np.ndenumerate(world.h_edges):
        if value in EDGE_KINDS:
            obstacles.append({"a": [r, c], "b": [r, c + 1], "kind": EDGE_KINDS[value]})
    for (r, c), value in np.ndenumerate(world.v_edges):
        if value in EDGE_KINDS:
            obstacles.append({"a": [r, c], "b": [r + 1, c], "kind": EDGE_KINDS[value]})
    return obstacles


def world_to_dict(world: rules.World) -> dict:
    """The map in drawable form: everything the viewer needs, drawn the same on every frame.
    Plain lists and ints only, so json.dumps works (numpy arrays are not JSON)."""
    n, m = world.shape
    cells = [(r, c) for r in range(n) for c in range(m)]
    return {
        "rows": n,
        "cols": m,
        "heights": world.heights.tolist(),
        "pits": [cell(c) for c in cells if rules.is_pit(world, c)],
        "goals": [cell(c) for c in cells if rules.is_goal_cell(world, c)],
        "slippery": [cell(c) + [rules.slip_success_prob(world, c)]
                     for c in cells if rules.is_slippery(world, c)],
        "obstacles": obstacles_to_list(world),
    }


def player_name(team: str, index: int) -> str:
    """Short name shown on the map: R1, R2, ... for runners, C1, C2, ... for chasers."""
    return f"{team[0].upper()}{index + 1}"


def player_to_dict(pid: int, team: str, index: int, pstate, stats) -> dict:
    """One player in drawable form.
    pid: unique over all players (sets the colour); index: position inside its team (sets the name)."""
    return {
        "id": pid,
        "name": player_name(team, index),
        "team": team,
        "pos": cell(pstate.pos),
        "stamina": int(pstate.stamina),
        "max_stamina": int(stats.max_stamina),
        "chain": int(pstate.chain),        # 0 = not mid-turn
    }


def action_to_dict(player: str, action: rules.Action) -> dict:
    """The action of a frame, e.g. {"player": "R1", "kind": "WALK", "dest": [2, 1]}."""
    return {"player": player, "kind": action.kind.name,
            "dest": None if action.dest is None else cell(action.dest)}


def action_label(player: str, action: rules.Action) -> str:
    """E.g. 'R1 · WALK → (2,1)' or 'R1 · REST'."""
    label = f"{player} · {action.kind.name}"
    if action.dest is not None:
        label += f" → ({action.dest[0]},{action.dest[1]})"
    return label


# =============================================================================
# Search lens
# =============================================================================
def search_players(state: SearchState, stats: list) -> list[dict]:
    """Every runner of a search state, in drawable form."""
    return [player_to_dict(r, "runner", r, p, stats[r]) for r, p in enumerate(state.runners)]


def path_to_frames(node, checkpoints, stats: list) -> list[dict]:
    """Follow the parents back from the goal node, then reverse (start -> goal).
    n actions give n + 1 frames; frame i shows the action that led to it."""
    path = []
    while node is not None:
        path.append(node)
        node = node.parent
    path.reverse()

    frames = []
    for i, n in enumerate(path):
        frame = {"players": search_players(n.state, stats), "cost": n.g,
                 "done": [cell(c) for k, c in enumerate(checkpoints) if n.state.is_done(k)]}
        if n.action is None:
            frame["label"] = f"Start | cost {n.g}"
        else:
            # The runner who did this action is the one acting in the PARENT state
            # (after a turn-ending action, n.state.acting is already the next runner).
            mover = player_name("runner", path[i - 1].state.acting)
            frame["label"] = f"{action_label(mover, n.action)} | cost {n.g}"
            frame["action"] = action_to_dict(mover, n.action)
        frames.append(frame)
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

    world_dict = world_to_dict(world)
    world_dict["goals"] = [cell(c) for c in checkpoints]   # checkpoint i <-> bit i of state.done
    data = {"world": world_dict, "lens": "search", "stats": stats}
    if node is None:                                   # no solution: the viewer says so
        data["frames"] = []
        return data

    stats["cost"] = node.g
    data["frames"] = path_to_frames(node, checkpoints, runners)
    return data


# =============================================================================
# Game lens (not written yet)
# =============================================================================
def game_players(state: GameState, runners_stats: list, chasers_stats: list) -> list[dict]:
    """Every runner and chaser of a game state, in drawable form."""
    runners = [player_to_dict(r, "runner", r, p, runners_stats[r])
               for r, p in enumerate(state.players[:state.num_runners])]
    chasers = [player_to_dict(state.num_runners + c, "chaser", c, p, chasers_stats[c])
               for c, p in enumerate(state.players[state.num_runners:])]
    return runners + chasers


def run_game(params: dict) -> dict:
    """Play the game out: one minimax / alpha-beta / expectimax search per turn, apply only the
    first action, record a frame. Stops when the state is terminal (finish, all out, max_rounds)."""
    world, runners, chasers = rules.load_config(params["config"])
    max_rounds = params["max_rounds"] if params.get("max_rounds") else 50
    problem = GameProblem(world, runners, chasers, max_rounds)
    state = problem.initial_state()

    frames = []
    # Frame 0: Start state
    frames.append({
        "players": game_players(state, runners, chasers),
        "cost": 0,
        "label": "Start"
    })

    total_nodes = 0
    while not problem.terminal_test(state):
        stats_obj = Stats()
        if state.is_runner_acting:
            # Runners always use the selected algorithm (usually expectimax for this experiment)
            if params["algo"] == "minimax":
                val, action = minimax(problem, state, params["depth"], stats_obj)
            elif params["algo"] == "alphabeta":
                val, action = alpha_beta(problem, state, params["depth"], float('-inf'), float('inf'), stats_obj)
            elif params["algo"] == "expectimax-ab":
                val, action = expectimax_alpha_beta(
                    problem, state, params["depth"], float("-inf"), float("inf"), stats_obj)
            else: # expectimax
                val, action = expectimax(problem, state, params["depth"], stats_obj)
        else:
            # Chasers behave based on --opponent-type
            if params["opponent_type"] == "optimal":
                # Chaser uses Alpha-Beta for speed, regardless of what the runner is using
                val, action = alpha_beta(problem, state, params["depth"], float('-inf'), float('inf'), stats_obj)
            else:
                # Random chaser: equal chance for any legal action
                import random
                actions = problem.actions(state)
                action = random.choice(actions) if actions else None
                val = 0 # No evaluation needed for random
        
        total_nodes += stats_obj.nodes

        if action is None:
            break

        mover = player_name("runner" if state.is_runner_acting else "chaser",
                            state.acting if state.is_runner_acting else state.acting - state.num_runners)
        label = f"{action_label(mover, action)} | eval {val:.2f}"
        
        state = problem.result(state, action)
        
        frames.append({
            "players": game_players(state, runners, chasers),
            "cost": 0, # cost is not used for game lens in the viewer
            "label": label,
            "action": action_to_dict(mover, action)
        })

    stats = {
        "algo": params["algo"],
        "depth": params["depth"],
        "eval": params["eval"],
        "nodes": total_nodes,
        "rounds_left": state.rounds_left,
        "result": ("Runners win" if problem.utility(state) > 0
                   else "Draw" if problem.utility(state) == 0
                   else "Chasers win")
    }

    return {
        "world": world_to_dict(world),
        "lens": "game",
        "frames": frames,
        "stats": stats
    }


# =============================================================================
# MDP lens
# =============================================================================
SOLVERS = {"vi": value_iteration, "pi": policy_iteration}


def mdp_overlay(mdp, V: dict, policy: dict, state: MDPState) -> dict:
    """V and pi on every cell, for the SLICE of the state space matching `state`
    (same stamina, chain counter and skip flag): one cell holds several states, so the
    map can only show one slice at a time. Cells with no such state get None."""
    n, m = mdp.world.shape
    values = [[None] * m for _ in range(n)]
    arrows = [[None] * m for _ in range(n)]
    for r in range(n):
        for c in range(m):
            s = MDPState((r, c), state.stamina, state.chain, state.skip)
            if s in V:
                values[r][c] = round(float(V[s]), 3)
            if s in policy:
                a = policy[s]
                arrows[r][c] = {"kind": a.kind.name, "dest": None if a.dest is None else cell(a.dest)}
    skip = " · loses next turn" if state.skip else ""
    return {"slice": f"stamina {state.stamina} · chain {state.chain}{skip}",
            "values": values, "policy": arrows}


def mdp_event(mdp, s, a, s2) -> str:
    """What happened on one rollout step, for the frame label."""
    if s.skip:
        return "lost turn"
    if s2 == DEAD:
        return "fell · DEAD"
    if s2 == GOAL:
        return "GOAL"
    if s2 == mdp.intended(s, a):
        return ""
    return "slipped · loses next turn" if s2.skip else "failed"


def run_mdp(params: dict) -> dict:
    """Solve the MDP with value or policy iteration, then show a rollout of pi (--view rollout)
    or one frame every k iterations (--view iterations)."""
    # A flag left out (None) keeps the config's value.
    mdp = load_mdp(params["config"], gamma=params["gamma"], living_reward=params["living_reward"],
                   death_reward=params["death_reward"], goal_reward=params["goal_reward"],
                   noise=params["noise"])
    keep = params["every"] if params["algo"] == "vi" else 1   # PI: every improvement step
    keep = keep if params["view"] == "iterations" else 0
    result = SOLVERS[params["algo"]](mdp, params["theta"], params["max_iter"], keep)

    start = mdp.initial_state()
    world_dict = world_to_dict(mdp.world)
    world_dict["goals"] = [cell(mdp.goal)]
    stats = {"algo": params["algo"], "gamma": mdp.gamma, "living_reward": mdp.living_reward,
             "noise": mdp.noise, "iterations": result.iterations,
             "states": len(result.V), "V_start": round(float(result.V[start]), 3)}
    data = {"world": world_dict, "lens": "mdp", "stats": stats}
    if mdp.is_terminal(start):
        data["frames"] = []
        return data

    if params["view"] == "iterations":
        data["frames"] = [mdp_frame(mdp, start.pstate, f"Iteration {k} | V(start) {V[start]:.3f}", start, V, policy)
                          for k, V, policy in result.snapshots]
        return data

    data["frames"], ep, total = rollout_frames(mdp, result.V, result.policy, params["seed"], params["max_steps"])
    stats.update({"seed": params["seed"], "outcome": ep.outcome, "total_reward": round(total, 3),
                  "steps": len(ep.actions)})
    return data


def mdp_frame(mdp, pstate, label, overlay_state, V, policy, action=None) -> dict:
    """One viewer frame: the runner, a label, and V / pi drawn for the runner's slice."""
    f = {"players": [player_to_dict(0, "runner", 0, pstate, mdp.runner)], "label": label,
         "overlay": mdp_overlay(mdp, V, policy, overlay_state)}
    if action is not None:
        f["action"] = action_to_dict("R1", action)
    return f


def rollout_frames(mdp, V: dict, policy: dict, seed: int, max_steps: int):
    """Frames of one rollout of `policy` from the start, outcomes sampled with `seed`
    (MDP lens: pi from VI / PI; RL lens: the learned greedy policy)."""
    start = mdp.initial_state()
    ep = simulate_policy(mdp, policy, seed, max_steps)
    frames = [mdp_frame(mdp, start.pstate, "Start | reward 0", start, V, policy)]
    total = 0.0
    last = start                                    # last non-terminal state (where it is drawn)
    for s, a, r, s2 in zip(ep.states, ep.actions, ep.rewards, ep.states[1:]):
        total += r
        if s2 == GOAL:
            shown = PlayerState(mdp.goal, last.stamina, 0)
        elif s2 == DEAD:
            shown = last.pstate                     # the fall cell is not in the state
        else:
            shown, last = s2.pstate, s2
        event = mdp_event(mdp, s, a, s2)
        label = f"{action_label('R1', a)} | reward {r:+g} · total {total:+g}" + (f" | {event}" if event else "")
        frames.append(mdp_frame(mdp, shown, label, last, V, policy, a))
    return frames, ep, total


# Parameters the page can switch between: (parameter, flag with several values, config key).
PRESETS = [("living_reward", "living_rewards", "demo_living_rewards"),
           ("noise", "noises", "demo_noises"),
           ("gamma", "gammas", "demo_gammas")]


def preset_values(params: dict):
    """Which parameter the page switches, and its values: the first flag given among
    --living-rewards / --noises / --gammas; else the first config list (mdp.demo_living_rewards,
    demo_noises, demo_gammas) whose parameter is not fixed by its own flag (e.g. --noise 2);
    else (None, None): a single run."""
    for name, flag, _ in PRESETS:
        if params.get(flag):
            return name, params[flag]
    with open(params["config"]) as f:
        block = json.load(f).get("mdp", {})
    for name, _, key in PRESETS:
        if block.get(key) and params.get(name) is None:
            return name, block[key]
    return None, None


def run_mdp_variants(params: dict) -> dict:
    """The MDP demo, solved once per value of one parameter (living reward, noise or gamma), so
    the page can switch between them live (see preset_values); otherwise a single run."""
    name, values = preset_values(params)
    if not values:
        return run_mdp(params)
    runs = [run_mdp({**params, name: v}) for v in values]
    data = dict(runs[0])
    label = name.replace("_", " ")
    data["variants"] = [{"name": label, "value": v, "stats": run["stats"], "frames": run["frames"]}
                        for v, run in zip(values, runs)]
    # start on the config's own value when it is one of them
    config_value = getattr(load_mdp(params["config"]), name)
    data["variant"] = next((k for k, v in enumerate(values) if v == config_value), 0)
    for run in runs:
        print_summary(run)
    return data


# =============================================================================
# RL lens (bonus)
# =============================================================================
RL_FLAGS = ["episodes", "alpha", "step_size", "epsilon_start", "epsilon_end",
            "epsilon_decay_episodes", "max_steps", "q_init", "world_seed"]


def run_rl(params: dict) -> dict:
    """Train Q-learning on the config's world (settings: the config's "rl" block, overridden by
    flags), then show a rollout of the learned greedy policy with max Q and its arrows.
    The model is used only AFTER training, to grade the policy (regret vs value iteration)."""
    rl = load_rl_settings(params["config"])
    rl.update({k: params[k] for k in RL_FLAGS if params.get(k) is not None})
    overrides = {k: params[k] for k in ("gamma", "living_reward", "noise") if params.get(k) is not None}
    mdp = load_mdp(params["config"], **overrides)
    check_settings(mdp, rl)
    env = load_env(params["config"], rl["world_seed"], **overrides)
    result = train(env, rl, params["agent_seed"])

    states = list(mdp.model())
    policy, V = greedy_policy(result, env, states), values(result, env, states)
    reference = optimal_policy(mdp, rl["theta_vi"], rl["eval_max_iter"])
    v_ref, v_pi, gap = regret(mdp, policy, reference, rl)
    tail = result.outcomes[-rl["smoothing_window"]:]

    world_dict = world_to_dict(mdp.world)
    world_dict["goals"] = [cell(mdp.goal)]
    stats = {"algo": f"q-learning ({rl['step_size']})", "gamma": mdp.gamma,
             "living_reward": mdp.living_reward, "noise": mdp.noise, "episodes": len(result.returns),
             "env_steps": result.env_steps,
             "train_success": round(tail.count("goal") / len(tail), 3),
             "V_pi_star": round(v_ref, 3), "V_learned": round(v_pi, 3), "regret": round(gap, 4)}
    data = {"world": world_dict, "lens": "rl", "stats": stats}
    data["frames"], ep, total = rollout_frames(mdp, V, policy, params["seed"], rl["max_steps"])
    stats.update({"seed": params["seed"], "outcome": ep.outcome, "total_reward": round(total, 3)})
    return data


RUNNERS = {"search": run_search, "game": run_game, "mdp": run_mdp_variants, "rl": run_rl}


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
    # "</" is escaped so no string in the data can close the <script> tag early.
    html = html.replace(PLACEHOLDER, json.dumps(data).replace("</", "<\\/"))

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
    g.add_argument("--algo", choices=["minimax", "alphabeta", "expectimax", "expectimax-ab"], default="alphabeta",
                   help="algorithm used for every move")
    g.add_argument("--opponent-type", choices=["optimal", "random"], default="optimal",
                   help="how the chasers behave: optimal (use search) or random (equal chance for any legal action)")
    g.add_argument("--depth", type=int, default=4, help="lookahead in plies, for each move")
    g.add_argument("--eval", choices=EVALS, default="distance",
                   help="evaluation function for states cut off at the depth limit")
    g.add_argument("--max-rounds", type=int, help="overrides the config's max_rounds")

    m = sub.add_parser("mdp", help="value or policy iteration")
    common(m)
    m.add_argument("--algo", choices=["vi", "pi"], default="vi", help="value or policy iteration")
    m.add_argument("--gamma", type=float, help="discount factor (default: the config's mdp.gamma)")
    m.add_argument("--living-reward", type=float,
                   help="reward for every turn that ends (default: the config's mdp.living_reward)")
    m.add_argument("--living-rewards", type=float, nargs="+", metavar="R",
                   help="solve once per value and switch between them in the page "
                        "(default: the config's mdp.demo_living_rewards, if any)")
    m.add_argument("--noises", type=float, nargs="+", metavar="N",
                   help="solve once per noise value and switch between them in the page "
                        "(default: the config's mdp.demo_noises, if any)")
    m.add_argument("--gammas", type=float, nargs="+", metavar="G",
                   help="solve once per gamma and switch between them in the page "
                        "(default: the config's mdp.demo_gammas, if any)")
    m.add_argument("--death-reward", type=float, help="reward on death (default: the config's)")
    m.add_argument("--goal-reward", type=float, help="reward on reaching the goal (default: the config's)")
    m.add_argument("--noise", type=float,
                   help="multiplies every failure / slip probability: 0 = deterministic, "
                        "2 = twice as risky (default: the config's mdp.noise, or 1)")
    m.add_argument("--theta", type=float, default=1e-6, help="convergence threshold")
    m.add_argument("--max-iter", type=int, default=1000, help="safety cap on iterations")
    m.add_argument("--view", choices=["rollout", "iterations"], default="rollout",
                   help="what the frames show")
    m.add_argument("--every", type=int, default=10, help="with iterations: one frame every k iterations")
    m.add_argument("--max-steps", type=int, default=50, help="with rollout: length cap")
    m.add_argument("--seed", type=int, default=0, help="RNG seed for the rollout outcomes")

    r = sub.add_parser("rl", help="Q-learning (bonus): learn without the model, then roll out")
    common(r)
    r.add_argument("--episodes", type=int, help="training episodes (default: the config's rl block)")
    r.add_argument("--alpha", type=float, help="constant step size, used with --step-size constant")
    r.add_argument("--step-size", choices=["constant", "visits", "rescaled"],
                   help="constant alpha, 1/N(s,a), or 1/(1+(1-gamma)N) (default: the config's)")
    r.add_argument("--epsilon-start", type=float, help="exploration at the first episode")
    r.add_argument("--epsilon-end", type=float, help="exploration floor")
    r.add_argument("--epsilon-decay-episodes", type=int, help="episodes to go from start to end")
    r.add_argument("--max-steps", type=int, help="time limit per episode (training and rollout)")
    r.add_argument("--q-init", type=float, help="Q of an action never tried")
    r.add_argument("--world-seed", type=int, help="seed of the world's randomness while training")
    r.add_argument("--agent-seed", type=int, default=0, help="seed of the agent's exploration")
    r.add_argument("--gamma", type=float, help="discount (default: the config's mdp.gamma)")
    r.add_argument("--living-reward", type=float, help="reward per turn (default: the config's)")
    r.add_argument("--noise", type=float, help="failure multiplier (default: the config's)")
    r.add_argument("--seed", type=int, default=0, help="RNG seed for the rollout outcomes")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data = RUNNERS[args.lens](vars(args))       # vars(args): the flags as a plain dict
    if "variants" not in data:                  # (the variants print one line each)
        print_summary(data)
    write_and_open(data, args.out, not args.no_open)


if __name__ == "__main__":
    main()
