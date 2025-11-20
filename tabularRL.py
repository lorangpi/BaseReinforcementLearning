import numpy as np
import argparse
import random
from gym.envs.registration import register
from functools import wraps
import numpy.linalg as la

# using max_episode_steps for new API
register(
	id='cliff-v0',
	entry_point='cliffWalking:Cliff',
	max_episode_steps=100,
)
register(
	id='gridworld-v0',
	entry_point='env:GridWorld',
	max_episode_steps=10,
)

def soft_max(values, T):
	v = np.asarray(values)
	z = v - np.max(v)
	exp_z = np.exp(z / T)
	probas = exp_z / np.sum(exp_z)
	return probas


def convert(*types):
	"""Convert function arguments via supplied types/conversion functions"""
	def decorate(f):
		@wraps(f)
		def wrapper(*args, **kwargs):
			new_args = [t(a) for t, a in zip(types, args)]
			return f(*new_args, **kwargs)
		return wrapper
	return decorate

class Combination:
	"""A feature from the combination of other features."""
	def __init__(self, features, terminals=None):
		self.length = sum(x.length for x in features)
		self._features = features

	@property 
	def terminals(self):
		return self._terminals

	def __call__(self, x):
		return np.concatenate([f(x) for f in self._features])


class Bias:
	"""A bias feature (always returns 1 except in terminal state)"""
	def __init__(self):
		self.length = 1

	def __call__(self, x):
		return np.ones(1)


class Identity:
	"""Identity mapping. Return the vector passed to it."""
	@convert(lambda x: x, int)
	def __init__(self, length):
		self.length = 1

	def __call__(self, x):
		x = np.array([x])
		assert(len(x) == self.length)
		return x


class BoltzmannPolicy:
	def __init__(self, temperature=0.005):
		self.T = temperature

	def __call__(self, values):
		probas = self.get_probas(values)
		action = np.random.choice(len(probas), size=1, p=probas)[0]
		return action

	def get_probas(self, values):
		return soft_max(values, self.T)

	def optimal(self, values):
		m = np.max(values)
		maxes = values == m
		probas = maxes/np.sum(maxes)
		action = np.random.choice(len(probas), size=1, p=probas)[0]
		return action


class EpsilonGreedyPolicy:
	def __init__(self, actions, epsilon=0.1):
		self.epsilon = epsilon
		self.actions = actions

	def __call__(self, values):
		if np.random.uniform(0., 1.) < 1. - self.epsilon:
			#return np.argmax(values)
			return np.random.choice(np.where(values == np.max(values))[0])
		else:
			return np.random.choice(len(values), size=1)[0]

	def optimal(self, values):
		return np.argmax(values)

	def get_probas(self, values):
		k = self.actions # total number of actions
		max_value = np.max(values)
		max_count = len(np.where(values == max_value)[0])
		prob_for_max = (1 - self.epsilon) / max_count + self.epsilon / k
		prob_for_non_max = self.epsilon / k
		P = np.full(len(values), prob_for_non_max)
		P[np.where(values == max_value)[0]] = prob_for_max
		return P

class TabularAlgo:
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose, double=False):
		self.q = np.zeros((n_states, n_actions))
		self.last_q = self.q
		self.q2 = np.zeros((n_states, n_actions))
		self.double = double
		self.lr = lr
		self.policy = policy
		self.gamma = gamma
		self.verbose = verbose
		self.t = 0

	def act(self, obs):
		if self.double:
			return self.policy(self.q[obs]+self.q2[obs])
		else:
			return self.policy(self.q[obs])

	def optimal_act(self, obs):
		if self.double:
			return self.policy.optimal(self.q[obs]+self.q2[obs])
		else:
			return self.policy.optimal(self.q[obs])
		
	def episode_learning(self, obs, action, cumul_r, env):
		raise NotImplementedError

	def train(self, env, n_div=100, ep_per_div=10):
		div_eval_rewards = []
		div_train_rewards = []
		for div in range(n_div):
			# training episodes
			for e in range(ep_per_div):
				obs = env.reset()
				action = self.act(obs)
				done = False
				cumul_r = 0
				while not done:
					obs, action, done, cumul_r = self.episode_learning(obs, action, cumul_r, env)
					if self.verbose:
						print(f'Segment: {div}, Episode: {e}, Cumul Reward: {round(cumul_r, 4)}')
				div_train_rewards.append(cumul_r)
			# evaluating episode
			cumul_r = self.evaluate(env)
			div_eval_rewards.append(cumul_r)
			if self.verbose:
				print(f'Segment: {div}, Testing Cumul Reward: {round(cumul_r, 4)}')

		return div_eval_rewards, div_train_rewards

	def evaluate(self, env, greedy=True, verbose=False):
		obs = env.reset()
		if verbose:
			print(obs)
		# env.render()
		done = False
		cumul_r = 0
		step_count = 0
		while not done and step_count<100:
			if greedy:
				action = self.optimal_act(obs)
			else:
				action = self.act(obs)
			obs, r, done, info = env.step(action)
			step_count +=1
			cumul_r += r
		return cumul_r


class TabularSarsa(TabularAlgo):
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose):
		super().__init__(policy, n_states, n_actions, lr, gamma, verbose)

	def episode_learning(self, obs, action, cumul_r, env):
		obs_p, r, done, info = env.step(action)
		action_p = self.act(obs_p)
		self.q[obs, action] = self.q[obs, action] + self.lr * \
							  (r + self.gamma * self.q[obs_p, action_p] - self.q[obs, action])
		cumul_r += r
		return obs_p, action_p, done, cumul_r

class TabularExpectedSarsa(TabularAlgo):
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose):
		super().__init__(policy, n_states, n_actions, lr, gamma, verbose)

	def episode_learning(self, obs, action, cumul_r, env):
		obs_p, r, done, info = env.step(action)
		expected_q_value = np.sum(self.policy.get_probas(self.q[obs_p]) * self.q[obs_p])
		self.q[obs, action] = self.q[obs, action] + self.lr * \
							  (r + self.gamma * expected_q_value - self.q[obs, action])
		cumul_r += r
		action_p = self.act(obs_p)
		return obs_p, action_p, done, cumul_r

class TabularQlearning(TabularAlgo):
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose):
		super().__init__(policy, n_states, n_actions, lr, gamma, verbose)

	def episode_learning(self, obs, action, cumul_r, env):
		obs_p, r, done, info = env.step(action)
		self.q[obs, action] = self.q[obs, action] + self.lr * \
							  (r + self.gamma * np.max(self.q[obs_p]) - self.q[obs, action])
		cumul_r += r
		action_p = self.act(obs_p)
		return obs_p, action_p, done, cumul_r

class TabularDoubleQlearning(TabularAlgo):
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose):
		super().__init__(policy, n_states, n_actions, lr, gamma, verbose, double=True)

	def episode_learning(self, obs, action, cumul_r, env):
		obs_p, r, done, info = env.step(action)
		if bool(random.getrandbits(1)):
			self.q[obs, action] = self.q[obs, action] + self.lr * \
								(r + self.gamma * self.q2[obs_p][np.random.choice(np.where(self.q[obs_p] == np.max(self.q[obs_p]))[0])] - self.q[obs, action])
		else:
			self.q2[obs, action] = self.q2[obs, action] + self.lr * \
								(r + self.gamma * self.q[obs_p][np.random.choice(np.where(self.q2[obs_p] == np.max(self.q2[obs_p]))[0])] - self.q2[obs, action])
		cumul_r += r
		action_p = self.act(obs_p)
		return obs_p, action_p, done, cumul_r

class TabularSpeedyQlearning(TabularAlgo):
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose):
		super().__init__(policy, n_states, n_actions, lr, gamma, verbose)

	def episode_learning(self, obs, action, cumul_r, env):
		obs_p, r, done, info = env.step(action)
		lr = 1/(self.t+1)
		self.q[obs, action] = self.q[obs, action] + lr * (r + self.gamma * np.max(self.last_q[obs_p]) - self.q[obs, action]) + \
								(1 - lr) * (r + self.gamma * np.max(self.q[obs_p]) - (r + self.gamma * np.max(self.last_q[obs, action])))
		cumul_r += r
		action_p = self.act(obs_p)
		self.t += 1
		self.last_q = self.q
		return obs_p, action_p, done, cumul_r

class LSTD(TabularAlgo):
	def __init__(self, policy, n_states, n_actions, lr, gamma, verbose):
		super().__init__(policy, n_states, n_actions, lr, gamma, verbose)
		self.n_states = n_states
		epsilon = 0.1
		self.n  = 2                       # number of features
		self.t  = 0                         # timestep
		self.z  = np.zeros(self.n)               # traces 
		self.A  = np.eye(self.n, self.n) * epsilon     # A^-1 . b = theta^*
		self.b  = np.zeros(self.n) 
		self.w = np.zeros((self.n, 1), dtype=np.float64)
		phi0 = Identity(self.n)
		phi1 = Bias()
		self.phi  = Combination((phi0, phi1))

	def set_q(self):
		for i in range(self.n_states):
			self.q[i] = np.dot(self.w,self.phi(i))

	def episode_learning(self, obs, action, cumul_r, env):
		obs_p, r, done, info = env.step(action)

		fvec = self.phi(obs)
		fvec_p = self.phi(obs_p)
		#print(obs, fvec)
		#print(fvec, fvec_p)
		gamma = self.gamma
		lmbda = self.lr
		#self.z = gamma * lmbda * self.z + fvec 
		#self.A += np.outer(self.z, (fvec - gamma*fvec_p))
		self.A += np.outer(fvec, (fvec - gamma*fvec_p))
		self.b += fvec * r
		self.w = np.array(np.dot(la.pinv(self.A), self.b))
		self.set_q()
		
		cumul_r += r
		action_p = self.act(obs_p)
		return obs_p, action_p, done, cumul_r

def get_algo(algo_type, policy, n_states, n_actions, lr=0.25, gamma=1, verbose=False):
	if algo_type == 'sarsa':
		algo = TabularSarsa(policy, n_states, n_actions, lr, gamma, verbose)
	elif algo_type == 'expected_sarsa':
		algo = TabularExpectedSarsa(policy, n_states, n_actions, lr, gamma, verbose)
	elif algo_type == 'Qlearning':
		algo = TabularQlearning(policy, n_states, n_actions, lr, gamma, verbose)
	elif algo_type == 'DoubleQlearning':
		algo = TabularDoubleQlearning(policy, n_states, n_actions, lr, gamma, verbose)
	elif algo_type == 'SpeedyQlearning':
		algo = TabularSpeedyQlearning(policy, n_states, n_actions, lr, gamma, verbose)
	elif algo_type == 'LSTD':
		algo = LSTD(policy, n_states, n_actions, lr, gamma, verbose)
	else:
		raise ValueError
	return algo


if __name__ == '__main__':
	import gym
	import matplotlib.pyplot as plt
	
	ap = argparse.ArgumentParser()
	ap.add_argument("--alg", default='expected_sarsa', help="Type of algo")
	ap.add_argument("--env", default="cliff-v0", help="env, cliff-v0 or gridworld-v0")
	ap.add_argument("-p","--policy", default='softmax', help="policy, softmax or e_greedy")
	ap.add_argument("-V", "--verbose", action='store_true', help="verbose")
	ap.add_argument("-lr", "--alpha", type=float, help="learning rate", default=0.25)
	ap.add_argument("-e", "--epsilon", type=float, help="exploration rate", default=0.1)
	args = vars(ap.parse_args())

	# Building the environment
	env = gym.make("CliffWalking-v0")
	policy_type = args['policy']
	algo_type = args['alg']

	if policy_type == 'softmax':
		policy = BoltzmannPolicy()
	elif policy_type == 'e_greedy':
		policy = EpsilonGreedyPolicy(env.action_space.n, epsilon=args['epsilon'])

	algo = get_algo(algo_type, policy, env.observation_space.n, env.action_space.n, lr=args['alpha'], verbose=args['verbose'])

	eval_cumul_r, train_cumul_r = algo.train(env, ep_per_div=1)

	
	#plt.plot(eval_cumul_r)
	plt.plot(train_cumul_r)
	ax = plt.gca()
	ax.set_ylim([-2500, 0])
	plt.title(args['alg'] + ' with ' + args['policy'] + ' alpha='+str(args['alpha']) + ' eps='+str(args['epsilon']))
	plt.show()