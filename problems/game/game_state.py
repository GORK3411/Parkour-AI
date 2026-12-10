"""State of the game lens: runners vs. chasers.

State = (all players' pstates, eliminated runners, finished runners, acting player, rounds left)
One player's turn is one ply. A round is one turn for every player.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from player import PlayerState


@dataclass(frozen=True, slots=True)
class GameState:
    players: tuple[PlayerState, ...]  # runners first, then chasers
    num_runners: int
    num_chasers: int
    acting: int = 0                   # index in players (0...num_runners+num_chasers-1)
    eliminated: int = 0               # bitmask: bit i = 1 if runner i is out
    finished: int = 0                 # bitmask: bit i = 1 if runner i reached the finish
    rounds_left: int = 10             # countdown: runners win if > 0 runners left at 0
    turn_count: int = 0               # Total plies taken so far

    @property
    def total_players(self) -> int:
        return self.num_runners + self.num_chasers

    @property
    def current(self) -> PlayerState:
        return self.players[self.acting]

    @property
    def is_runner_acting(self) -> bool:
        return self.acting < self.num_runners

    @property
    def is_chaser_acting(self) -> bool:
        return self.acting >= self.num_runners

    def is_eliminated(self, i: int) -> bool:
        return (self.eliminated >> i) & 1 == 1

    def is_finished(self, i: int) -> bool:
        return (self.finished >> i) & 1 == 1

    def mark_eliminated(self, i: int) -> GameState:
        return replace(self, eliminated=self.eliminated | (1 << i))

    def mark_finished(self, i: int) -> GameState:
        return replace(self, finished=self.finished | (1 << i))

    def occupied(self) -> set:
        """Cells held by the other players who are still in the game.
        A finished runner stays on their goal cell and blocks others."""
        occ = set()
        for i, p in enumerate(self.players):
            if i == self.acting:
                continue
            if i < self.num_runners:
                # Finished runners STAY on the map and block the cell.
                # Eliminated runners are removed.
                if not self.is_eliminated(i):
                    occ.add(p.pos)
            else:
                occ.add(p.pos)
        return occ

    def with_current(self, pstate: PlayerState) -> GameState:
        players = list(self.players)
        players[self.acting] = pstate.as_flag()
        return replace(self, players=tuple(players))

    def next_player(self) -> GameState:
        """Hand the turn to the next player. If a full round finished, decrement rounds_left."""
        next_idx = (self.acting + 1) % self.total_players
        next_rounds = self.rounds_left
        if next_idx == 0:
            next_rounds -= 1
        
        # Skip eliminated or finished runners
        new_state = replace(self, acting=next_idx, rounds_left=next_rounds)
        
        # We use a set to avoid infinite loops if everyone is skipped
        visited = {next_idx}
        while new_state.acting < new_state.num_runners and (new_state.is_eliminated(new_state.acting) or new_state.is_finished(new_state.acting)):
            next_idx = (new_state.acting + 1) % new_state.total_players
            if next_idx == 0:
                # Only decrement rounds if we haven't already decremented in this call
                if next_rounds == self.rounds_left:
                    next_rounds -= 1
            
            new_state = replace(new_state, acting=next_idx, rounds_left=next_rounds)
            if next_idx in visited:
                break
            visited.add(next_idx)
            
        return new_state
