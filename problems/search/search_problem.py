from fringes.fringe import Fringe
from search_state import SearchState
from rules.actions import Action
class SearchProblem:
    def __init__(self):
        pass
    def intial_state(self):
        pass

    def actions(self,state):
        pass

    def result(self, state, action):
        pass

    def cost(self, state, action , sucessor_state):
        pass

    def goal_test(self,state : SearchState):
        pass

class Node:
    state: SearchState
    parent: Node # previous Node
    action: Action #action that led to this Node
    g: int # cost

def graph_search(problem : SearchProblem, fringe :Fringe):
    pass
