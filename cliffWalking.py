import numpy as np

import gym
from gym import spaces
from gym.utils import seeding

ROWS = 4
COLS = 12
S = (3, 0)
G = (3, 11)


class Cliff(gym.Env):
    metadata = {'render.modes': ['human']}
    def __init__(self):
        self.end = False
        self.pos = S
        self.board = np.zeros([4, 12])
        # add cliff marked as -1
        self.board[3, 1:11] = -1
        self.n_actions = 4
        self.n_states = 48
        self.rows = 4
        self.cols = 12
        self.reset()

        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_space = spaces.Discrete(self.n_states) 

    def reset(self):
        self.end = False
        self.pos = S
        state = self.coord2ind(self.pos)
        return state

    def step(self, action):
        if action == "U":
            loc = (self.pos[0] - 1, self.pos[1])
        elif action == "D":
            loc = (self.pos[0] + 1, self.pos[1])
        elif action == "L":
            loc = (self.pos[0], self.pos[1] - 1)
        else:
            loc = (self.pos[0], self.pos[1] + 1)
        # check legitimacy
        if loc[0] >= 0 and loc[0] <= 3:
            if loc[1] >= 0 and loc[1] <= 11:
                self.pos = loc

        if self.pos == G:
            self.end = True
            #print("Game ends reaching goal")
        if self.board[self.pos] == -1:
            self.end = True
            #print("Game ends falling off cliff")

        state = self.coord2ind(self.pos)

        return state, self.giveReward(), self.end, {}

    def coord2ind(self, coord):
        row, col = coord
        assert(row < self.rows)
        assert(col < self.cols)
        print(self.cols * row + col)
        return self.cols * row + col

    def giveReward(self):
        # give reward
        if self.pos == G:
            return -1
        if self.board[self.pos] == 0:
            return -1
        return -100

    def render(self, mode='human'):
        for i in range(0, ROWS):
            print('-------------------------------------------------')
            out = '| '
            for j in range(0, COLS):
                if self.board[i, j] == -1:
                    token = '*'
                if self.board[i, j] == 0:
                    token = '0'
                if (i, j) == self.pos:
                    token = 'S'
                if (i, j) == G:
                    token = 'G'
                out += token + ' | '
            print(out)
        print('-------------------------------------------------')