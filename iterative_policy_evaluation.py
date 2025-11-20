import gym
from gym.envs.registration import register
import numpy as np

# using max_episode_steps for new API

register(
    id='gridworld-v0',
    entry_point='env:GridWorld',
    max_episode_steps=10,
)

env = gym.make("gridworld-v0")

n_state = env.observation_space.n
print("N states (4x4):", n_state)
n_action = env.action_space.n
print("M actions (U, R, D, L):", n_action)

env.reset()

def policy_evaluation(env, policy, gamma, theta, state_values):
    """
    policy_evaluation: 		estimate state values based on the policy
    
    @param env:       		OpenAI Gym environment
    @param policy:    		policy matrix containing actions and their probability in each state
    @param gamma:     		discount factor
    @param theta: 			evaluation will stop once values for all states are less than theta
    @param state_values: 	initial state values

    @return:         		new state values of the given policy
    """
    delta = theta*2
    state_len = n_state
    action_len = n_action
    while (delta > theta):
        delta = 0
        # for all state
        for s in range(state_len):
            # we will get new state value
            new_s = 0
            # for all actions
            for a in range(action_len):
                env.reset_state(s)
                # get the current transitions list (U,D,L,R)
                transitions_prob = 1
                next_state, reward, done, _ = env.step(a)
                transitions_list = [[transitions_prob, next_state, reward, done]]
                # for all transitions from currect state
                for i in transitions_list:
                    transition_prob, next_state, reward, done = i
                    new_s += policy[s,a]*transition_prob*(reward+gamma*state_values[next_state])
        
            delta = max(delta, np.abs(new_s - state_values[s])) 
            state_values[s] = new_s
    return state_values


if __name__ == "__main__":
    # discount factor gamma
    gamma = 1
    # intial policy: agents can take actions at equal probability
    policy = np.ones((n_state, n_action))/n_action
    # initial state values
    state_values = np.zeros(n_state)
    theta = 0.0001


    print("****** Intial policy ******")
    print(policy)
    print("****** Gamma (discount factor) ******")
    print(gamma)
    print("****** Theta ******")
    print(theta)
    state_values = policy_evaluation(env, policy, gamma, theta, state_values)
    print("****** Best state values ******")
    print(np.round(state_values.reshape(4,4), 3))
    print("NOTICE: state values are higher as you get closer to the goal.")