class SearchProblem:
    def __init__(self, initial_state:tuple[int,int] ,goals: list[tuple[int,int]]):
        self.initial_state = initial_state
        self.goals = {}
        for g in goals:
            self.goals[g] = False

    def actions(self,state):
        pass

    def result(self, state, action):
        pass

    def cost(self, state, action , sucessor_state):
        pass

    def goal_test(self):
        for key, value in self.goals.items():
            if value == False:
                return False
        return True

