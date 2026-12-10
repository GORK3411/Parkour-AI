"""
Adversarial 2x2 experiment as required by CLAUDE.md:
  - Agent (Runner) assumes Optimal (Alpha-Beta) or Random (Expectimax) opponent.
  - Opponent (Chaser) is actually Optimal (Alpha-Beta) or Random.
  - 30 games per cell (total 120 games).
  - Fixed seeds for reproducibility.
  - Reports win rates and node counts.
"""
from __future__ import annotations

import random
import time
import numpy as np
import rules
from problems.game.game_problem import GameProblem
from problems.game.game_state import GameState
from problems.game.adversarial import minimax, alpha_beta, expectimax, Stats

# Configuration
CONFIG_FILE = "config.json"
NUM_GAMES_PER_CELL = 30
DEPTH = 4  # Increased from 2 to 4 for more realistic strategic depth
MAX_ROUNDS = 20

def run_game(problem: GameProblem, agent_type: str, opponent_type: str, seed: int) -> tuple[bool, int, int]:
    """Runs a single game. Returns (Runner wins?, runner_nodes, chaser_nodes)."""
    random.seed(seed)
    np.random.seed(seed)
    state = problem.initial_state()
    
    runner_nodes = 0
    chaser_nodes = 0
    
    while not problem.terminal_test(state):
        stats_obj = Stats()
        if state.is_runner_acting:
            # Runner agent
            if agent_type == "optimal":
                val, action = alpha_beta(problem, state, DEPTH, float('-inf'), float('inf'), stats_obj)
            else: # assumes random -> expectimax
                val, action = expectimax(problem, state, DEPTH, stats_obj)
            runner_nodes += stats_obj.nodes
        else:
            # Chaser opponent
            if opponent_type == "optimal":
                val, action = alpha_beta(problem, state, DEPTH, float('-inf'), float('inf'), stats_obj)
                chaser_nodes += stats_obj.nodes
            else: # random
                actions = problem.actions(state)
                action = random.choice(actions) if actions else None
        
        if action is None:
            break
        state = problem.result(state, action)
        
    runner_win = problem.utility(state) > 0
    return runner_win, runner_nodes, chaser_nodes

def run_experiment():
    world, runners, chasers = rules.load_config(CONFIG_FILE)
    # Use a small round limit for the experiment
    problem = GameProblem(world, runners, chasers, max_rounds=MAX_ROUNDS)
    
    # 2x2 structure: (Agent Assumes) x (Actual Opponent)
    agent_types = ["optimal", "random"]
    opponent_types = ["optimal", "random"]
    
    print(f"--- Adversarial 2x2 Experiment ({NUM_GAMES_PER_CELL} games per cell, depth {DEPTH}) ---")
    print(f"{'Agent Assumes':<15} | {'Actual Opponent':<15} | {'Win Rate':<10} | {'Avg Runner Nodes':<18}")
    print("-" * 65)
    
    results = {}
    
    # Track node counts for Minimax vs Alpha-Beta requirement
    # We'll run one extra comparison for node counts
    mm_nodes = 0
    ab_nodes = 0
    
    # Use one game to compare MM and AB nodes
    state = problem.initial_state()
    st_mm = Stats()
    minimax(problem, state, DEPTH, st_mm)
    st_ab = Stats()
    alpha_beta(problem, state, DEPTH, float('-inf'), float('inf'), st_ab)
    mm_nodes = st_mm.nodes
    ab_nodes = st_ab.nodes

    for agent_assumes in agent_types:
        for actual_opponent in opponent_types:
            wins = 0
            total_runner_nodes = 0
            
            for i in range(NUM_GAMES_PER_CELL):
                win, r_nodes, _ = run_game(problem, agent_assumes, actual_opponent, seed=i)
                if win:
                    wins += 1
                total_runner_nodes += r_nodes
            
            win_rate = (wins / NUM_GAMES_PER_CELL) * 100
            avg_nodes = total_runner_nodes / NUM_GAMES_PER_CELL
            print(f"{agent_assumes:<15} | {actual_opponent:<15} | {win_rate:>8.1f}% | {avg_nodes:>18.1f}")
            results[(agent_assumes, actual_opponent)] = win_rate

    print("\n--- Algorithm Efficiency ---")
    print(f"Nodes expanded (Depth {DEPTH}):")
    print(f"  Minimax:    {mm_nodes:,}")
    print(f"  Alpha-Beta: {ab_nodes:,}")
    print(f"  Reduction:  {(1 - ab_nodes/mm_nodes)*100:.1f}%")

if __name__ == "__main__":
    run_experiment()
