"""LIFO fringe -> depth-first search."""
from problems.search.fringes.fringe import Fringe
from problems.search.node import Node


class StackFringe(Fringe):
    """Last in, first out: the deepest node is expanded first (DFS)."""
    def __init__(self):
        self.items: list[Node] = []

    def push(self, node: Node) -> None:
        self.items.append(node)

    def pop(self) -> Node:
        return self.items.pop()          # take from the end = most recent

    def is_empty(self) -> bool:
        return not self.items

    def __len__(self) -> int:
        return len(self.items)
