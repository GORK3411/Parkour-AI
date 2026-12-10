"""Logic for the adversarial game: runners vs. chasers."""
from __future__ import annotations

from dataclasses import replace
from problems.game.game_state import GameState
from rules.actions import Action, Kind
from rules.effects import apply, at_goal
from rules.moves import legal_actions
from rules.world import World, Pos, height
from player import Player, PlayerState


class GameProblem:
    def __init__(self, world: World, runners: list[Player], chasers: list[Player], max_rounds: int = 50):
        self.world = world
        self.runners = runners
        self.chasers = chasers
        self.players = runners + chasers
        self.max_rounds = max_rounds
        
        # Pre-calculate goal positions for the evaluation function
        import numpy as np
        self.goals = [tuple(int(x) for x in c) for c in np.argwhere(self.world.grid == -1)]

    def initial_state(self) -> GameState:
        pstates = tuple(PlayerState(pos=p.start, stamina=p.stamina) for p in self.players)
        return GameState(
            players=pstates,
            num_runners=len(self.runners),
            num_chasers=len(self.chasers),
            rounds_left=self.max_rounds,
            turn_count=0
        )

    def actions(self, state: GameState) -> list[Action]:
        if self.terminal_test(state):
            return []
        
        pstate = state.current
        stats = self.players[state.acting]
        
        occ = state.occupied()
        if state.is_chaser_acting:
            # Chasers can land on active runners to tag them.
            # They are still blocked by other chasers and finished runners.
            active_runners_pos = {state.players[i].pos for i in range(state.num_runners) 
                                 if not state.is_eliminated(i) and not state.is_finished(i)}
            occ -= active_runners_pos
        
        return legal_actions(pstate, occ, stats, self.world)

    def result(self, state: GameState, action: Action) -> GameState:
        stats = self.players[state.acting]
        pstate = apply(state.current, action, stats, self.world)
        successor = state.with_current(pstate)
        
        # Check for finish (only if runner is acting and not mid-chain)
        if state.is_runner_acting and not pstate.mid_turn:
            if self.is_at_finish(pstate.pos):
                # RULE: A flag can only be used by ONE runner.
                # If this flag was already claimed by another runner, this runner cannot finish here.
                # We track claimed flags by the positions of already finished runners.
                claimed_positions = {state.players[i].pos for i in range(state.num_runners) if state.is_finished(i)}
                if pstate.pos not in claimed_positions:
                    successor = successor.mark_finished(state.acting)
        
        # Check for tag (if chaser is acting, any runner at its position is out)
        if state.is_chaser_acting:
            for i in range(state.num_runners):
                if not successor.is_eliminated(i) and not successor.is_finished(i):
                    if successor.players[i].pos == pstate.pos:
                        successor = successor.mark_eliminated(i)
        
        # Turn ends if action ends turn
        if action.ends_turn:
            successor = successor.next_player()
            successor = replace(successor, turn_count=state.turn_count + 1)
            
        return successor

    def is_at_finish(self, pos: Pos) -> bool:
        """A runner wins if they reach a goal cell (-1 in grid)."""
        return self.world.grid[pos] == -1

    def terminal_test(self, state: GameState) -> bool:
        # ALL runners must be either finished or eliminated
        if (state.finished | state.eliminated) == (1 << state.num_runners) - 1:
            return True
        # Rounds ran out
        if state.rounds_left <= 0:
            return True
        return False

    def utility(self, state: GameState) -> float:
        """Utility for runners (MAX). Positive favors runners, negative favors chasers."""
        # Massive rewards for finishing, massive penalties for being caught
        finished_count = bin(state.finished).count('1')
        eliminated_count = bin(state.eliminated).count('1')
        return float(finished_count * 1000 - eliminated_count * 1000)

    def evaluation(self, state: GameState) -> float:
        """Heuristic for non-terminal states. Positive favors runners, negative favors chasers."""
        score = 0.0
        
        # 1. Evaluate Runners
        for i in range(state.num_runners):
            if state.is_eliminated(i):
                score -= 1000.0
                continue
            if state.is_finished(i):
                score += 1000.0
                continue
            
            p = state.players[i]
            
            # CRITICAL: If the runner is ALREADY on a goal, give them the win score now!
            if self.is_at_finish(p.pos):
                score += 2000.0
                continue

            # Runner wants to be close to ANY goal
            min_dist_to_goal = min(self.dist(p.pos, g) for g in self.goals) if self.goals else 0
            score += 200.0 / (min_dist_to_goal + 1.0)
            
            # Runner wants to be far from chasers
            for j in range(state.num_runners, state.total_players):
                chaser_p = state.players[j]
                d = self.dist(p.pos, chaser_p.pos)
                if d < 3: 
                    score -= 50.0 / (d + 0.1)

        # 2. Evaluate Chasers
        for j in range(state.num_runners, state.total_players):
            chaser_pos = state.players[j].pos
            active_runners = [state.players[i].pos for i in range(state.num_runners) 
                             if not state.is_eliminated(i) and not state.is_finished(i)]
            
            if active_runners:
                min_dist_to_runner = min(self.dist(chaser_pos, r_pos) for r_pos in active_runners)
                score -= 150.0 / (min_dist_to_runner + 1.0)
        
        # 3. Turn Penalty
        score -= state.turn_count * 5.0

        return score

    def dist(self, p1: Pos, p2: Pos) -> int:
        """Chebyshev distance (8-way movement)."""
        return max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
