import numpy as np
import argparse

from cliffWalking_env import Cliff

ROWS = 4
COLS = 12
S = (3, 0)
G = (3, 11)


class Agent:
	def __init__(self, exp_rate=0.3, lr=0.1, sarsa=True):
		self.cliff = Cliff()
		self.actions = ["U", "L", "R", "D"]
		self.states = []  # record position and action of each episode
		self.pos = S
		self.exp_rate = exp_rate
		self.lr = lr
		self.sarsa = sarsa
		self.state_actions = {}
		for i in range(ROWS):
			for j in range(COLS):
				self.state_actions[(i, j)] = {}
				for a in self.actions:
					self.state_actions[(i, j)][a] = 0

	def chooseAction(self):
		# epsilon-greedy
		mx_nxt_reward = -999
		action = ""

		if np.random.uniform(0, 1) <= self.exp_rate:
			action = np.random.choice(self.actions)
		else:
			# greedy action
			for a in self.actions:
				current_position = self.pos
				nxt_reward = self.state_actions[current_position][a]
				if nxt_reward >= mx_nxt_reward:
					action = a
					mx_nxt_reward = nxt_reward
		return action

	def reset(self):
		self.states = []
		self.cliff = Cliff()
		self.pos = S

	def play(self, episodes=10):
		for _ in range(episodes):
			while 1:
				
				curr_state = self.pos
				cur_reward = self.cliff.giveReward()
				action = self.chooseAction()

				# next position
				self.cliff.pos = self.cliff.step(action)[0]
				self.pos = self.cliff.pos

				self.states.append([curr_state, action, cur_reward])
				if self.cliff.end:
					break
			# game end update estimates
			reward = self.cliff.giveReward()
			#print("End game reward", reward)
			# reward of all actions in end state is same
			for a in self.actions:
				self.state_actions[self.pos][a] = reward

			if self.sarsa:
				for s in reversed(self.states):
					pos, action, r = s[0], s[1], s[2]
					current_value = self.state_actions[pos][action]
					reward = current_value + self.lr * (r + reward - current_value)
					self.state_actions[pos][action] = round(reward, 3)
			else:
				for s in reversed(self.states):
					pos, action, r = s[0], s[1], s[2]
					current_value = self.state_actions[pos][action]
					reward = current_value + self.lr * (r + reward - current_value)
					self.state_actions[pos][action] = round(reward, 3)
					# update using the max value of S'
					reward = np.max(list(self.state_actions[pos].values()))  # max

			self.reset()


def renderRoute(states):
	board = np.zeros([4, 12])
	# add cliff marked as -1
	board[3, 1:11] = -1
	for i in range(0, ROWS):
		print('-------------------------------------------------')
		out = '| '
		for j in range(0, COLS):
			token = '0'
			if board[i, j] == -1:
				token = '*'
			if (i, j) in states:
				token = 'R'
			if (i, j) == G:
				token = 'G'
			out += token + ' | '
		print(out)
	print('-------------------------------------------------') 


if __name__ == "__main__":

	ap = argparse.ArgumentParser()
	ap.add_argument("--alg", default="sarsa", help="Type of algo")
	ap.add_argument("--episodes", default=500, type=int, help="nbr of episodes")
	args = vars(ap.parse_args())

	if args['alg']=='sarsa':
		# Sarsa
		print("sarsa training ... ")
		ag = Agent(exp_rate=0.1, sarsa=True)
		ag.play(episodes=args['episodes'])
		ag_op = Agent(exp_rate=0)
		ag_op.state_actions = ag.state_actions

		states = []
		while 1:
			curr_state = ag_op.pos
			action = ag_op.chooseAction()
			states.append(curr_state)
			#print("current position {} |action {}".format(curr_state, action))

			# next position
			ag_op.cliff.pos = ag_op.cliff.step(action)[0]
			ag_op.pos = ag_op.cliff.pos

			if ag_op.cliff.end:
				break

		renderRoute(states)

	else:
		# Q-learning
		print("q-learning training ... ")
		ag = Agent(exp_rate=0.1, sarsa=False)
		ag.play(episodes=args['episodes'])
		ag_op = Agent(exp_rate=0)
		ag_op.state_actions = ag.state_actions

		states = []
		while 1:
			curr_state = ag_op.pos
			action = ag_op.chooseAction()
			states.append(curr_state)
			#print("current position {} |action {}".format(curr_state, action))

			# next position
			ag_op.cliff.pos = ag_op.cliff.step(action)[0]
			ag_op.pos = ag_op.cliff.pos

			if ag_op.cliff.end:
				break

		renderRoute(states)