import numpy as np

from environment import make_env


def evaluate_random(num_episodes=100, seed=1000):
    env = make_env()
    returns = []

    env.action_space.seed(seed)

    for episode in range(num_episodes):
        obs, info = env.reset(seed=seed + episode)

        episode_return = 0
        done = False

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            done = terminated or truncated

        returns.append(episode_return)

        print(
            f"Episode {episode + 1}/{num_episodes} | "
            f"Return: {episode_return}"
        )

    env.close()

    return np.array(returns)


if __name__ == "__main__":
    np.savez_compressed(
        "results/random_baseline.npz",
        returns=returns
    )