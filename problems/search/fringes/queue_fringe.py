"""FIFO fringe -> breadth-first search."""
from collections import deque

from problems.search.fringes.fringe import Fringe
from problems.search.node import Node


class QueueFringe(Fringe):
    """First in, first out: the shallowest node is expanded first (BFS).
    BFS minimises the number of actions, not the path cost (obstacles cost 0)."""
    def __init__(self):
        self.items: deque[Node] = deque()  # deque: O(1) pop from the left

    def push(self, node: Node) -> None:
        self.items.append(node)

    def pop(self) -> Node:
        return self.items.popleft()        # take from the front = oldest

    def is_empty(self) -> bool:
        return not self.items

    def __len__(self) -> int:
        return len(self.items)
