import numpy as np
import gym
import matplotlib.pyplot as plt
from tabularRL import *
from statistics import mean

espilons = np.logspace(start=-0.00001, stop=-1, num=8, endpoint = True)
learning_rates = np.logspace(start=-0.1, stop=-2, num=5, endpoint = True)
samples = 5

# Building the environment
env = gym.make("CliffWalking-v0")

res_speedy = []
res_q = {}

print(espilons)
print(learning_rates)

for eps in espilons:
    for i in range(samples):
        print('SpeedyQlearning epsilon {}, sample {}'.format(eps, i))
        buffer = []
        policy = EpsilonGreedyPolicy(env.action_space.n, epsilon=eps)
        algo = get_algo('SpeedyQlearning', policy, env.observation_space.n, env.action_space.n, lr=0.1)
        eval_cumul_r, train_cumul_r = algo.train(env, ep_per_seg=10)
        #res = list(map(lambda x: x>-30, eval_cumul_r)).index(True)
        res = mean(eval_cumul_r)
        buffer.append(res)
    res = mean(buffer)
    res_speedy.append(res)

for lr in learning_rates:
    res_q_lr = []
    for eps in espilons:
        for i in range(samples):
            print('Qlearning epsilon {}, learning rate {}, sample {}'.format(eps, lr, i))
            buffer = []
            policy = EpsilonGreedyPolicy(env.action_space.n, epsilon=eps)
            algo = get_algo('Qlearning', policy, env.observation_space.n, env.action_space.n, lr=lr)
            eval_cumul_r, train_cumul_r = algo.train(env, ep_per_seg=10)
            res = mean(eval_cumul_r)
            buffer.append(res)
        res = mean(buffer)
        res_q_lr.append(res)
    name = 'Qlearning, lr:' + str(lr)
    res_q.update({name:res_q_lr})

print(espilons)
print(res_speedy)
print(res_q)

plt.plot(espilons, res_speedy, label='SpeedyQlearning')
for key, value in res_q.items():
    plt.plot(espilons, value, label=key)

#ax = plt.gca()
#ax.set_ylim([-2500, 0])
#plt.xscale("log")
plt.title('Average evaluation reward (Speedy & Qlearning)')
plt.legend(loc="upper left")
plt.show()
plt.savefig('SpeedyVsQlearning.png')