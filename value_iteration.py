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

def value_iteration(env, gamma, theta):
    """
    value_iteration: 
    
    @param env:            OpenAI Gym environment
    @param gamma:          discount factor
    @param theta:          the evaluation will stop once values for all states are less than the threshold
    
    @return state_values:   inital state values
    @return policy:         policy matrix containing actions and their probability in each state
    """
    state_len = n_state
    action_len = n_action
    
    delta = theta*2
    
    # initialize state value estimates
    states_values = np.zeros((state_len))
    
    # loop until convergence in state values
    while delta > theta:
        delta = 0
        # for all states
        for s in range(state_len):
            # new state values array for all actions
            temp_array = np.zeros((action_len))
            # for all actions
            for a in range(action_len):
                env.reset_state(s)
                transitions_prob = 1
                next_state, reward, done, _ = env.step(a)
                if s in [0,15] or next_state in [0,15]:
                    done = True
                else:
                    done = False
                transitions_list = [[transitions_prob, next_state, reward, done]]
                # for all probability transitions from current state
                for i in transitions_list:
                    transition_prob, next_state, reward, done = i
                    if (done):                    
                        temp_array[a] += transition_prob * reward
                    else:
                        temp_array[a] += transition_prob * (reward + gamma * states_values[next_state])
            # max state value
            v_max = np.max(temp_array)
            # compare old delta with new delta
            delta = max(delta, np.abs(v_max - states_values[s]))
            states_values[s] = v_max
            
    # extract the policy from states
    policy = np.zeros((state_len, action_len))
    for s in range(state_len):
        temp_array = np.zeros((action_len))
        for a in range(action_len):
            env.reset_state(s)
            transitions_prob = 1
            next_state, reward, done, _ = env.step(a)
            transitions_list = [[transitions_prob, next_state, reward, done]]
            for i in transitions_list:
                transition_prob, next_state, reward, done = i
                temp_array[a] += transition_prob * (reward + gamma * states_values[next_state])
        # take max action every time
        policy[s, np.argmax(temp_array)] = 1
    
    return states_values, policy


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
    # call the policy iteration method
    states_values, policy = value_iteration(env, gamma, theta)

    # state values are higher close to the goal
    print(np.round(states_values.reshape(4,4),5))

    # policy shows the optimal action to take in the grid world
    print(np.round(policy.reshape(16,4),3))


