"""State of the search lens: only what changes from one move to the next.

State = (every runner's pstate, checkpoints done, acting runner)
  pstate = (position, stamina, mid-turn flag)   -- see player.PlayerState
Only the acting runner can be mid-turn.
Size: (n*m * (max_stamina + 1))^R * R * 2 * 2^C for R runners and C checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from player import PlayerState


@dataclass(frozen=True, slots=True)  # frozen -> hashable, usable in the closed set
class SearchState:
    runners: tuple[PlayerState, ...]  # runners[r] = pstate of runner r
    done: int = 0                     # bitmask: bit i = 1 once checkpoint i is done
    acting: int = 0                   # index of the runner whose turn it is

    @property
    def num_runners(self) -> int:
        return len(self.runners)

    # --- checkpoints ---------------------------------------------------------
    # A checkpoint is done once ANY runner reaches it (on the cell, not mid-turn;
    # checked by rules.at_goal) and it stays done.
    def is_done(self, i: int) -> bool:
        return (self.done >> i) & 1 == 1

    def mark_done(self, i: int) -> SearchState:
        return replace(self, done=self.done | (1 << i))

    def all_done(self, num_checkpoints: int) -> bool:
        """Goal test: every checkpoint done."""
        return self.done == (1 << num_checkpoints) - 1

    # --- acting runner -------------------------------------------------------
    @property
    def current(self) -> PlayerState:
        """pstate of the acting runner (the one the rules are applied to)."""
        return self.runners[self.acting]

    @property
    def mid_turn(self) -> bool:
        return self.current.mid_turn

    def occupied(self) -> set:
        """Cells held by the other runners (they block the acting runner)."""
        return {p.pos for r, p in enumerate(self.runners) if r != self.acting}

    def with_current(self, pstate: PlayerState) -> SearchState:
        """Replace the acting runner's pstate (chain collapsed to a 0/1 flag)."""
        runners = list(self.runners)
        runners[self.acting] = pstate.as_flag()
        return replace(self, runners=tuple(runners))

    def next_runner(self) -> SearchState:
        """Hand the turn to the next runner in the fixed order.
        Call after a turn-ending action (the rules have already reset its chain)."""
        return replace(self, acting=(self.acting + 1) % self.num_runners)
