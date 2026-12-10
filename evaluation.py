import numpy as np
import torch

from environment import make_env
from agent import DQNAgent


def evaluate_policy(agent, num_episodes=10, epsilon=0.05, seed=1000, gamma=0.99):
    env = make_env()
    returns = []
    biases = []

    with torch.no_grad():
        for episode in range(num_episodes):
            obs, info = env.reset(seed=seed + episode)
            
            # force start game (avoid greedy selection of NOOP)
            obs, reward, terminated, truncated, info = env.step(1)
            episode_return = 0
            done = False

            predicted_q = []
            rewards = []
            
            lives = info["lives"]
            while not done:
                action = agent.select_action(obs, epsilon)
                if epsilon == 0:
                    state = torch.tensor(np.array(obs), dtype=torch.float32)
                    state = state.to(agent.device)
                    state = state.unsqueeze(0)
                    q = agent.online(state)[0, action].item()
                    predicted_q.append(q)

                obs, reward, terminated, truncated, info = env.step(action)
                # force start game after death
                if lives > info["lives"]:
                    lives = info["lives"]
                    obs, reward, terminated, truncated, info = env.step(1)

                rewards.append(float(np.sign(reward)))
                episode_return += reward
                done = terminated or truncated

            if epsilon == 0:
                actual_q = np.zeros(len(rewards))
                G = 0
                for t in reversed(range(len(rewards))):
                    G = rewards[t] + gamma * G
                    actual_q[t] = G

                # calculate mean estimation bias for this episode
                bias = np.mean(np.array(predicted_q) - actual_q)

                biases.append(bias)
            returns.append(episode_return)

    env.close()
    return np.array(returns), np.array(biases)