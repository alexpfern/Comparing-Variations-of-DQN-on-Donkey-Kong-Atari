import torch
import random
import numpy as np

from dataclasses import dataclass

from environment import make_env
from agent import DQNAgent
from replay_buffer import ReplayBuffer, Transition

from evaluation import evaluate_policy

import os
from dataclasses import asdict

@dataclass
class DQNConfig:
    num_steps: int = 500000
    learning_rate: float = 1e-4
    gamma: float = 0.99
    buffer_capacity: int = 25000
    batch_size: int = 32
    learning_starts: int = 10000
    train_frequency: int = 4
    target_update_frequency: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    epsilon_decay_steps: int = 250000
    double: bool = True
    seed: int = 0
    checkpoint_freq: int = 25000
    eval_frequency: int = 25_000
    eval_episodes: int = 10
    dueling: bool = False
    
def get_epsilon(step, config):
    fraction = min(step / config.epsilon_decay_steps, 1.0)
    return (config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start))

def train_dqn(config):
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    if config.double and config.dueling:
        algorithm = "duel_ddqn"
    elif config.double:
        algorithm = "ddqn"
    elif config.dueling:
        algorithm = "duel"
    else:
        algorithm = "dqn"
    run_name = f"{algorithm}_seed{config.seed}"
    results_path = f"results/{run_name}.npz"

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    env = make_env()
    obs, info = env.reset(seed=config.seed)

    agent = DQNAgent(
        num_actions=env.action_space.n,
        learning_rate=config.learning_rate,
        dueling=config.dueling
    )

    buffer = ReplayBuffer(config.buffer_capacity)

    episode_return = 0
    episode_returns = []
    episode_steps = []
    losses = []
    eval_steps = []
    eval_returns = []
    eval_biases = []

    for step in range(1, config.num_steps + 1):
        epsilon = get_epsilon(step, config)
        action = agent.select_action(obs, epsilon)
        next_obs, reward, terminated, truncated, info = env.step(action)
        buffer.add(
            Transition(
                obs=torch.tensor(obs, dtype=torch.uint8),
                act=action,
                reward=float(np.sign(reward)),
                next_obs=torch.tensor(next_obs, dtype=torch.uint8),
                done=terminated
            )
        )
        episode_return += reward
        obs = next_obs
        if (step >= config.learning_starts and len(buffer) >= config.batch_size and step % config.train_frequency == 0):
            batch = buffer.sample(config.batch_size)
            loss = agent.update_dqn(
                batch,
                config.gamma,
                double=config.double
            )
            losses.append(loss)
            
        if step % config.target_update_frequency == 0:
            agent.update_target_network()
            
        if terminated or truncated:
            episode_returns.append(episode_return)
            episode_steps.append(step)
            episode_return = 0
            obs, info = env.reset()

        if step % 1000 == 0:
            mean_return = (np.mean(episode_returns[-10:]) if episode_returns else 0.0)
            mean_loss = (np.mean(losses[-100:]) if losses else 0.0)

            print(
                f"Step: {step}/{config.num_steps} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Episodes: {len(episode_returns)} | "
                f"Mean Return: {mean_return:.2f} | "
                f"Loss: {mean_loss:.4f}"
            )
        
        if (step % config.eval_frequency == 0 or step == config.num_steps):
            rng_state = random.getstate()
            try:
                returns, biases = evaluate_policy(agent,num_episodes=config.eval_episodes,gamma=config.gamma, epsilon=0.0)
            finally:
                random.setstate(rng_state)

            eval_steps.append(step)
            eval_returns.append(returns)
            eval_biases.append(biases)

            print(
                f"Evaluation at step {step} | "
                f"Mean return: {np.mean(returns):.2f} | "
                f"Std: {np.std(returns):.2f} | "
                f"Mean bias: {np.mean(biases):.4f} | "
                f"Bias std: {np.std(biases):.4f}"
            )
        
        if (step % config.checkpoint_freq == 0 or step == config.num_steps):
            checkpoint_path = f"checkpoints/{run_name}.pt"
            agent.save_checkpoint(checkpoint_path, step)
            save_results(results_path, episode_returns, episode_steps, losses, eval_steps, eval_returns, eval_biases, config)
            print(f"Checkpoint saved at step {step}")

    env.close()

    return agent, episode_returns, episode_steps, losses

def save_results(path,episode_returns,episode_steps,losses,eval_steps,eval_returns,eval_biases,config):
    np.savez_compressed(
        path,
        episode_returns=np.array(episode_returns),
        episode_steps=np.array(episode_steps),
        losses=np.array(losses),
        eval_steps=np.array(eval_steps),
        eval_returns=np.array(eval_returns),
        eval_biases=np.array(eval_biases),
        **asdict(config)
    )

if __name__ == "__main__":
    config = DQNConfig(
        num_steps=2000000,
        learning_rate=1e-4,
        gamma=0.99,
        buffer_capacity=25_000,
        batch_size=32,
        learning_starts=10_000,
        train_frequency=4,
        target_update_frequency=1000,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_steps=250_000,
        checkpoint_freq=25_000,
        eval_frequency=25000,
        eval_episodes=10,
        seed = 2,
        double = False,
        dueling = True,
    )
    agent, returns, steps, losses = train_dqn(config)