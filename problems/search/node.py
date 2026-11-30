"""Search tree node: a state plus how we reached it (parent, action, path cost)."""
from __future__ import annotations

from dataclasses import dataclass

from problems.search.search_state import SearchState
from rules import Action


@dataclass
class Node:
    state: SearchState
    parent: Node | None = None     # previous node (None for the root)
    action: Action | None = None   # action that led from parent to this node
    g: int = 0                     # path cost from the initial state

    def path(self) -> list[Action]:
        """Actions from the initial state to this node, in order."""
        actions = []
        node = self
        while node.parent is not None:
            actions.append(node.action)
            node = node.parent
        actions.reverse()
        return actions
