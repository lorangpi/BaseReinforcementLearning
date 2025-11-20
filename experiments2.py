import numpy as np
import gym
import matplotlib.pyplot as plt
from tabularRL import *
from statistics import mean

espilons = [0.01,0.05,0.1,0.3,0.5,0.7,0.9]
learning_rates = np.logspace(start=-2, stop=-0.1, num=5, endpoint = True)
samples = 5

# Building the environment
env = gym.make("CliffWalking-v0")

res_q = {}

print(espilons)
print(learning_rates)

algs = ['sarsa', 'expected_sarsa', 'Qlearning', 'DoubleQlearning']

for alg in algs:
    for lr in learning_rates:
        res_q_lr = []
        for eps in espilons:
            for i in range(samples):
                print('{} {}, learning rate {}, sample {}'.format(alg, eps, lr, i))
                buffer = []
                policy = EpsilonGreedyPolicy(env.action_space.n, epsilon=eps)
                algo = get_algo(alg, policy, env.observation_space.n, env.action_space.n, lr=lr)
                eval_cumul_r, train_cumul_r = algo.train(env, ep_per_seg=10)
                res = mean(eval_cumul_r)
                buffer.append(res)
            res = mean(buffer)
            res_q_lr.append(res)
        name = alg+ ', lr:' + str(lr)
        res_q.update({name:res_q_lr})

    for key, value in res_q.items():
        plt.plot(espilons, value, label=key)
    #plt.xscale("log")
    plt.title('Average evaluation reward ' + alg)
    plt.legend(loc="upper left")
    plt.show()
    plt.savefig(alg+'.png')
    plt.clf()