import numpy as np

import gym
from gym import spaces
from gym.utils import seeding

""" n x n gridworld
"""

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

class GridWorld(gym.Env):
  metadata = {'render.modes': ['human']}

  def __init__(self, n=4): #'random'):
    self.n = n
    self.n_states = self.n ** 2
    self.terminal_states = [0, self.n_states - 1]
    self.absorbing_state = self.n_states - 1
    self.done = False
    self.start_state = None #if not isinstance(start_state, str) else np.random.rand(n**2)
    self.reset()
    self.high = [(self.n**2)-1]
    self.low = [0]

    self.action_space = spaces.Discrete(4)
    self.observation_space = spaces.Discrete(self.n_states) 
    #self._seed()

  def step(self, action):
    assert self.action_space.contains(action)

    if self.state in self.terminal_states:
        self.done = True
        return self.state, 0, True, {}

    [row, col] = self.ind2coord(self.state)

    if action == UP:
      row = max(row - 1, 0)
    elif action == DOWN:
      row = min(row + 1, self.n - 1)
    elif action == RIGHT:
      col = min(col + 1, self.n - 1)
    elif action == LEFT:
      col = max(col - 1, 0)

    new_state = self.coord2ind([row, col])

    reward = -1

    self.state = new_state

    return self.state, reward, False, {}

  def ind2coord(self, index):
    assert(index >= 0)

    col = index // self.n
    row = index % self.n

    return [row, col]

  def coord2ind(self, coord):
    [row, col] = coord
    assert(row < self.n)
    assert(col < self.n)

    return col * self.n + row

  def reset(self):
    self.state = self.start_state if isinstance(self.start_state, int) else np.random.randint(self.n_states-1)
    self.done = False
    return self.state

  def reset_state(self, s):
    self.start_state = s
    self.state = self.reset()
    return self.state

  def _render(self, mode='human', close=False):
    pass