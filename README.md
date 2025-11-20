# Reinforcement Learning Algorithms

This repository contains a collection of classic tabular
reinforcement-learning and bandit algorithms, along with small
experiments and visualizations that illustrate their behavior. The goal
is to provide clear, minimal implementations for studying and comparing
standard RL methods.

## Contents

### Core RL Algorithms

-   **Dynamic Programming:** `iterative_policy_evaluation.py`,
    `policy_iteration.py`, `value_iteration.py`
-   **Monte-Carlo Control:** `MC_control.py`
-   **TD Learning:**
    -   SARSA variants: `only_sarsa.py`, `sarsa_qlearning.py`,
        `trueonlineSarsa.py`
    -   Q-learning extensions: `AC.py`, `AC_eligibility.py`
    -   Speed-ups and comparisons: `Speedy_Qlearning.png`,
        `TrueOnlineSarsa.png`, `DOubleQLearning.png`

### Multi-Armed Bandits

Notebooks demonstrating: - ε-greedy exploration - Softmax (Boltzmann)
action selection - Upper-Confidence-Bound (UCB) exploration

### Environments

-   `env.py` --- base environment helpers
-   `cliffWalking_env.py`, `cliffWalking.py` --- classical cliff-walking
    gridworld

### Experiments & Visualizations

-   `experiments.py`, `experiments2.py` --- experiment drivers
-   Learning-curve plots and comparison figures

### Utilities

-   `tabularRL.py` --- shared tabular RL utilities

## Purpose

This repository provides: - Minimal, readable implementations of RL
algorithms - Visual comparisons of learning behavior (on-policy vs
off-policy, TD vs MC, eligibility traces, actor-critic) - Exploration of
exploration strategies in bandits - Tools for running small RL
experiments and examining convergence patterns
