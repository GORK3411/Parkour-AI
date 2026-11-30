"""Priority fringes -> UCS (g), greedy (h) and A* (g + h).

They share one binary heap; each subclass only says how to compute a node's
priority. A heuristic is any function h(state) -> number."""
import heapq
from itertools import count
from typing import Callable

from problems.search.fringes.fringe import Fringe
from problems.search.node import Node
from problems.search.search_state import SearchState

Heuristic = Callable[[SearchState], float]


class PriorityFringe(Fringe):
    """Pops the node with the lowest priority. Subclasses define priority(node)."""
    def __init__(self):
        self.heap: list[tuple[float, int, Node]] = []
        # Tie-breaker: nodes with equal priority come out in insertion order (FIFO),
        # and heapq never has to compare two Node objects (which it cannot do).
        self.counter = count()

    def priority(self, node: Node) -> float:
        raise NotImplementedError

    def push(self, node: Node) -> None:
        heapq.heappush(self.heap, (self.priority(node), next(self.counter), node))

    def pop(self) -> Node:
        return heapq.heappop(self.heap)[2]   # drop priority and tie-breaker

    def is_empty(self) -> bool:
        return not self.heap

    def __len__(self) -> int:
        return len(self.heap)


class UCSFringe(PriorityFringe):
    """Uniform-cost search: f(n) = g(n), the path cost so far."""
    def priority(self, node: Node) -> float:
        return node.g


class GreedyFringe(PriorityFringe):
    """Greedy best-first search: f(n) = h(n), ignores the cost already paid."""
    def __init__(self, h: Heuristic):
        super().__init__()
        self.h = h

    def priority(self, node: Node) -> float:
        return self.h(node.state)


class AStarFringe(PriorityFringe):
    """A*: f(n) = g(n) + h(n). Optimal with graph search if h is consistent."""
    def __init__(self, h: Heuristic):
        super().__init__()
        self.h = h

    def priority(self, node: Node) -> float:
        return node.g + self.h(node.state)
