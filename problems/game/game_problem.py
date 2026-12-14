"""Logic for the adversarial game: runners vs. chasers."""
from __future__ import annotations

from dataclasses import replace
from problems.game.game_state import GameState
from rules.actions import Action, Kind
from rules.effects import apply, at_goal
from rules.moves import legal_actions
from rules.world import World, Pos, height, is_pit
from player import Player, PlayerState

# Same numbers as evaluation / utility. A bound that ignored any of them would
# cut a branch whose real score sits outside the window.
FINISH = 1000.0       # runner already at the finish, or who will get there
CAUGHT = 1000.0       # runner already tagged, or who will be tagged
ON_GOAL = 2000.0      # standing on a goal before the finish is recorded
APPROACH = 200.0      # distance bonus: APPROACH / (distance + 1)
FEAR = 50.0           # runner penalty when a chaser is within FEAR_RANGE
FEAR_EPS = 0.1
FEAR_RANGE = 3
HUNT = 150.0          # chaser bonus for being close to a runner: HUNT / (distance + 1)
TURN = 5.0            # subtracted once per ply already played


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
        self._prepare_score_bounds()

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
        return float(finished_count * FINISH - eliminated_count * CAUGHT)

    def evaluation(self, state: GameState) -> float:
        """Heuristic for non-terminal states. Positive favors runners, negative favors chasers."""
        score = 0.0

        # A goal held by a player is out of play for the others, so it must not
        # attract them: otherwise a runner parked on a goal (or a chaser standing
        # on one) keeps pulling the free runners toward a flag they cannot use.
        occupied_cells = {p.pos for p in state.players}
        available_goals = [g for g in self.goals if g not in occupied_cells]

        # 1. Evaluate Runners
        for i in range(state.num_runners):
            if state.is_eliminated(i):
                score -= CAUGHT
                continue
            if state.is_finished(i):
                score += FINISH
                continue
            
            p = state.players[i]
            
            # CRITICAL: If the runner is ALREADY on a goal, give them the win score now!
            if self.is_at_finish(p.pos):
                score += ON_GOAL
                continue

            # Runner wants to be close to any STILL-AVAILABLE goal
            if available_goals:
                min_dist_to_goal = min(self.dist(p.pos, g) for g in available_goals)
                score += APPROACH / (min_dist_to_goal + 1.0)
            
            # Runner wants to be far from chasers
            for j in range(state.num_runners, state.total_players):
                chaser_p = state.players[j]
                d = self.dist(p.pos, chaser_p.pos)
                if d < FEAR_RANGE:
                    score -= FEAR / (d + FEAR_EPS)

        # 2. Evaluate Chasers
        for j in range(state.num_runners, state.total_players):
            chaser_pos = state.players[j].pos
            active_runners = [state.players[i].pos for i in range(state.num_runners) 
                             if not state.is_eliminated(i) and not state.is_finished(i)]
            
            if active_runners:
                min_dist_to_runner = min(self.dist(chaser_pos, r_pos) for r_pos in active_runners)
                score -= HUNT / (min_dist_to_runner + 1.0)
        
        # 3. Turn Penalty
        score -= state.turn_count * TURN

        return score

    def _prepare_score_bounds(self) -> None:
        """Map facts used by score_bounds: how far apart two cells can be, and how
        good or bad the distance bonus can be off a goal."""
        n, m = self.world.shape
        cells = [(r, c) for r in range(n) for c in range(m) if not is_pit(self.world, (r, c))]
        self._max_dist = 0
        self._min_dist = 0
        if len(cells) >= 2:
            self._min_dist = 1
            self._max_dist = max(self.dist(a, b) for a in cells for b in cells)

        goal_set = set(self.goals)
        off_goal = [c for c in cells if c not in goal_set]
        self._has_off_goal = bool(off_goal)
        if self.goals and off_goal:
            nearest = [min(self.dist(c, g) for g in self.goals) for c in off_goal]
            self._best_approach = max(APPROACH / (d + 1.0) for d in nearest)
            if len(self.players) < len(self.goals):
                # At least one goal is always free. Occupied goals are dropped
                # from the reward, so the nearest usable goal can be as far away
                # as the farthest goal; bound the bonus by that worst case.
                farthest = [max(self.dist(c, g) for g in self.goals) for c in off_goal]
                self._worst_approach = min(APPROACH / (d + 1.0) for d in farthest)
            else:
                # Every goal could be occupied at once, so the bonus may drop to 0.
                self._worst_approach = 0.0
            self._goal_gap = max(self.dist(g, c) for g in self.goals for c in cells)
        elif self.goals:
            self._best_approach = ON_GOAL
            self._worst_approach = ON_GOAL
            self._goal_gap = max(self.dist(g, c) for g in self.goals for c in cells) if cells else 0
        else:
            self._best_approach = APPROACH
            self._worst_approach = APPROACH
            self._goal_gap = self._max_dist

    def score_bounds(self, state: GameState) -> tuple[float, float]:
        """Lowest and highest score the search can still return from this state.

        Finished and tagged runners are already fixed. Everyone still in play can
        finish (+1000), be tagged (−1000), or be scored by the heuristic, including
        the +2000 for standing on a goal, distance, nearby chasers, and the turn
        penalty. Terminal states have only one score, the utility.
        """
        if self.terminal_test(state):
            utility = self.utility(state)
            return utility, utility

        finished = bin(state.finished).count("1")
        eliminated = bin(state.eliminated).count("1")
        active = state.num_runners - finished - eliminated
        fixed = FINISH * finished - CAUGHT * eliminated

        # Time running out scores the runners still in play as 0, which sits
        # between finishing and being tagged.
        utility_high = fixed + FINISH * active
        utility_low = fixed - CAUGHT * active

        # A non-terminal state still has rounds left. Each later end-of-turn
        # makes the turn penalty worse; the best penalty is the one we have now.
        extra_turns = max(0, state.rounds_left * state.total_players - 1)
        turn_best = -TURN * state.turn_count
        turn_worst = -TURN * (state.turn_count + extra_turns)

        n_goals = len(self.goals)
        n_chasers = state.num_chasers
        if n_goals:
            on_goal = min(active, n_goals)
            off_goal = active - on_goal
            best_runners = on_goal * ON_GOAL + off_goal * self._best_approach
        else:
            off_goal = active
            best_runners = active * APPROACH

        if self._max_dist >= FEAR_RANGE:
            prox_high = 0.0
        else:
            prox_high = -FEAR / (self._max_dist + FEAR_EPS)
        best_prox = off_goal * n_chasers * prox_high

        if active and n_chasers:
            hunt_high = n_chasers * (-HUNT / (self._goal_gap + 1.0))
            hunt_low = n_chasers * (-HUNT / (self._min_dist + 1.0))
        else:
            hunt_high = 0.0
            hunt_low = 0.0

        high_eval = fixed + best_runners + best_prox + hunt_high + turn_best

        if not self._has_off_goal and n_goals:
            live_each = ON_GOAL
            prox_each = 0.0
        else:
            live_each = self._worst_approach if n_goals else APPROACH
            if self._min_dist < FEAR_RANGE:
                prox_each = n_chasers * (-FEAR / (self._min_dist + FEAR_EPS))
            else:
                prox_each = 0.0

        # Keep k runners in play and tag the rest. k = 0 is the terminal utility,
        # already covered by utility_low. The expression is linear in k, so the
        # worst evaluation is at k = 1 or k = active.
        coef = CAUGHT + live_each + prox_each
        base = fixed - CAUGHT * active + hunt_low + turn_worst
        low_eval = min(base + coef, base + coef * active)
        return min(utility_low, low_eval), max(utility_high, high_eval)

    def dist(self, p1: Pos, p2: Pos) -> int:
        """Chebyshev distance (8-way movement)."""
        return max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
