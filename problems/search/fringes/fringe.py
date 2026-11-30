"""Fringe interface. Each search algorithm is just a different fringe:
stack = DFS, queue = BFS, priority on g = UCS, on h = greedy, on g + h = A*.
A priority fringe computes the priority itself from the node (node.g and a
heuristic given to its constructor), so graph_search never needs to know."""
from problems.search.node import Node


class Fringe:
    def push(self, node: Node) -> None:
        raise NotImplementedError

    def pop(self) -> Node:
        raise NotImplementedError

    def is_empty(self) -> bool:
        raise NotImplementedError
