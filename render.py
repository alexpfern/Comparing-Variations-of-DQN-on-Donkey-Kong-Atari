import numpy as np
import torch
import time

from environment import make_env
from agent import DQNAgent


def visualize_agent(agent, num_episodes=5, epsilon=0.0, seed=0):
    env = make_env(render_mode="human")
    agent.online.eval()

    with torch.no_grad():
        for episode in range(num_episodes):
            obs, info = env.reset(seed=seed + episode)
            obs, reward, terminated, truncated, info = env.step(1)
            done = False
            episode_return = 0
            steps = 0
            
            lives = info["lives"]

            while not done:
                action = agent.select_action(obs, epsilon)
                print(f"Step: {steps} | Action: {action}")

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )
                if lives > info["lives"]:
                    lives = info["lives"]
                    obs, reward, terminated, truncated, info = env.step(1)

                episode_return += reward
                steps += 1
                done = terminated or truncated

                time.sleep(0.03)

            print(
                f"Episode: {episode + 1} | "
                f"Return: {episode_return} | "
                f"Steps: {steps} | "
                f"Lives: {lives}"
            )

    env.close()

if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    env = make_env()
    nb_actions = env.action_space.n
    env.close()

    agent = DQNAgent(num_actions=nb_actions, device=device, dueling=True)

    checkpoint = torch.load(
        "checkpoints/duel_seed4_2000000.pt",
        map_location=device
    )

    print(checkpoint.keys())

    agent.online.load_state_dict(checkpoint["online"])

    visualize_agent(agent, num_episodes=5)