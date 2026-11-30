"""One fringe per search algorithm (see fringe.py)."""
from problems.search.fringes.fringe import Fringe
from problems.search.fringes.stack_fringe import StackFringe
from problems.search.fringes.queue_fringe import QueueFringe
from problems.search.fringes.priority_fringe import (
    Heuristic, PriorityFringe, UCSFringe, GreedyFringe, AStarFringe,
)

__all__ = [
    "Fringe", "StackFringe", "QueueFringe", "Heuristic",
    "PriorityFringe", "UCSFringe", "GreedyFringe", "AStarFringe",
]
