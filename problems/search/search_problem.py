"""Generic search problem interface and the one generic graph search."""
from problems.search.fringes.fringe import Fringe
from problems.search.node import Node


class SearchProblem:
    """The five components of a search problem. A concrete problem subclasses this."""

    def initial_state(self):
        raise NotImplementedError

    def actions(self, state):
        """Legal actions in `state`."""
        raise NotImplementedError

    def result(self, state, action):
        """Successor state (transition model)."""
        raise NotImplementedError

    def cost(self, state, action, successor_state):
        """Step cost of `action`."""
        raise NotImplementedError

    def goal_test(self, state) -> bool:
        raise NotImplementedError


def graph_search(problem: SearchProblem, fringe: Fringe):
    """Generic graph search; the fringe decides the order (DFS, BFS, UCS, greedy, A*).
    Goal test on removal, closed set of expanded states.
    Returns (goal node or None, number of expanded states)."""
    closed = set()
    fringe.push(Node(problem.initial_state()))
    expanded = 0
    while not fringe.is_empty():
        node = fringe.pop()
        if problem.goal_test(node.state):          # goal test on removal
            return node, expanded
        if node.state in closed:                   # already expanded via another path
            continue
        closed.add(node.state)
        expanded += 1
        for action in problem.actions(node.state):
            child = problem.result(node.state, action)
            if child not in closed:                # optimization only; the check above ensures correctness
                g = node.g + problem.cost(node.state, action, child)
                fringe.push(Node(child, node, action, g))
    return None, expanded
