"""Generic search problem interface and the one generic graph search."""
from problems.search.fringes.fringe import Fringe
from problems.search.node import Node
from rules.actions import Action
from rules.moves import legal_actions
from problems.search.search_state import SearchState
from rules.world import World, is_goal_cell
from rules.effects import at_goal,apply
from player import Player, PlayerState, Pos


def checkpoints_from_grid(world: World) -> list[Pos]:
    """PLACEHOLDER until the group decides where checkpoints come from:
    every goal cell (-1 in grid), in row-major order. Checkpoint i <-> bit i of SearchState.done."""
    n, m = world.shape
    return [(r, c) for r in range(n) for c in range(m) if is_goal_cell(world, (r, c))]


class SearchProblem:
    """The five components of a search problem. A concrete problem subclasses this."""
    def __init__(self, world: World, players: list[Player], checkpoints: list[Pos]):
        self.world = world
        self.players = players          # runners, in turn order
        self.checkpoints = checkpoints  # checkpoint i <-> bit i of SearchState.done

    def initial_state(self) -> SearchState:
        runners = tuple(
            PlayerState(pos=p.start, stamina=p.stamina)  # chain = 0: not mid-turn
            for p in self.players
        )
        state = SearchState(runners)            # done = 0, acting = 0 (runner 0 moves first)
        for i, cell in enumerate(self.checkpoints):
            if any(at_goal(r, cell) for r in runners):
                state = state.mark_done(i)      # a runner may start on a checkpoint
        return state

    def actions(self, state: SearchState):
        """Legal actions in `state`."""
        return legal_actions(state.current, state.occupied(), self.players[state.acting], self.world)

    def result(self, state: SearchState , action:Action):
        """Successor state (transition model).
        1. the acting runner does the action (rules.apply: move, pay, chain, end of turn)
        2. checkpoints the runner now stands on are marked done (not if mid-chain)
        3. if the action ended the turn, the next runner plays; mid-chain, the same runner goes on"""
        pstate = apply(state.current, action, self.players[state.acting], self.world)
        successor = state.with_current(pstate)        # chain counter collapsed to a 0/1 flag

        for i, cell in enumerate(self.checkpoints):
            if at_goal(pstate, cell):                 # on the cell and not in a chain
                successor = successor.mark_done(i)

        if action.ends_turn:
            successor = successor.next_runner()
        return successor

    def cost(self, state: SearchState, action:Action, successor_state:SearchState):
        """Step cost of `action`: path cost = number of turns taken by all runners.
        A turn-ending action (walk, jump, drop, rest, END_TURN) costs 1; an obstacle costs 0,
        so a whole chain plus its END_TURN costs 1."""
        return 1 if action.ends_turn else 0

    def goal_test(self, state: SearchState) -> bool:
        """Every checkpoint done (by any runner, on the cell and not mid-chain)."""
        return state.all_done(len(self.checkpoints))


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
