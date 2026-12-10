import numpy as np
import matplotlib.pyplot as plt

dqn_seed3 = np.load("results/dqn_seed3.npz")
dqn_seed4 = np.load("results/dqn_seed4.npz")
dqn_seed2 = np.load("results/dqn_seed2.npz")
dqn_eval = [dqn_seed3["eval_returns"], dqn_seed4["eval_returns"], dqn_seed2["eval_returns"]]
dqn_eval_mean = np.mean(dqn_eval, axis=(0,2))
dqn_eval_std = np.std(dqn_eval, axis=(0,2))

ddqn_seed3 = np.load("results/ddqn_seed3.npz")
ddqn_seed4 = np.load("results/ddqn_seed4.npz")
ddqn_seed2 = np.load("results/ddqn_seed2.npz")
ddqn_eval = [ddqn_seed3["eval_returns"], ddqn_seed4["eval_returns"], ddqn_seed2["eval_returns"]]
ddqn_eval_mean = np.mean(ddqn_eval, axis=(0,2))
ddqn_eval_std = np.std(ddqn_eval, axis=(0,2))

duel_seed3 = np.load("results/duel_seed3.npz")
duel_seed4 = np.load("results/duel_seed4.npz")
duel_seed2 = np.load("results/duel_seed2.npz")
duel_eval = [duel_seed3["eval_returns"], duel_seed4["eval_returns"], duel_seed2["eval_returns"]]
duel_eval_mean = np.mean(duel_eval, axis=(0,2))
duel_eval_std = np.std(duel_eval, axis=(0,2))

random = np.load("results/random_baseline.npz")
random_mean = np.mean(random["returns"])

plt.plot(dqn_seed3["eval_steps"], dqn_eval_mean, label="DQN")
plt.fill_between(dqn_seed3["eval_steps"], dqn_eval_mean - dqn_eval_std, dqn_eval_mean + dqn_eval_std, alpha=0.2)
plt.plot(ddqn_seed3["eval_steps"], ddqn_eval_mean, label="Double DQN")
plt.fill_between(ddqn_seed3["eval_steps"], ddqn_eval_mean - ddqn_eval_std, ddqn_eval_mean + ddqn_eval_std, alpha=0.2)
plt.plot(duel_seed3["eval_steps"], duel_eval_mean, label="Dueling DQN")
plt.fill_between(duel_seed3["eval_steps"], duel_eval_mean - duel_eval_std, duel_eval_mean + duel_eval_std, alpha=0.2)
plt.axhline(y=random_mean, color = "black", linestyle = "--",label = "Random Baseline")

plt.xlabel("Training Steps")
plt.ylabel("Mean Evaluation Return")
plt.title("Evaluation Returns")
plt.legend(fontsize="small")
plt.grid(alpha=0.3)
plt.show()

dqn_bias = [dqn_seed3["eval_biases"], dqn_seed4["eval_biases"], dqn_seed2["eval_biases"]]
dqn_bias_mean = np.mean(dqn_bias, axis=(0,2))
dqn_bias_std = np.std(dqn_bias, axis=(0,2))
ddqn_bias = [ddqn_seed3["eval_biases"], ddqn_seed4["eval_biases"], ddqn_seed2["eval_biases"]]
ddqn_bias_mean = np.mean(ddqn_bias, axis=(0,2))
ddqn_bias_std = np.std(ddqn_bias, axis=(0,2))
duel_bias = [duel_seed3["eval_biases"], duel_seed4["eval_biases"], duel_seed2["eval_biases"]]
duel_bias_mean = np.mean(duel_bias, axis=(0,2))
duel_bias_std = np.std(duel_bias, axis=(0,2))

plt.plot(dqn_seed3["eval_steps"], dqn_bias_mean, label="DQN")
plt.fill_between(dqn_seed3["eval_steps"], dqn_bias_mean - dqn_bias_std, dqn_bias_mean + dqn_bias_std, alpha=0.2)
plt.plot(ddqn_seed3["eval_steps"], ddqn_bias_mean, label="Double DQN")
plt.fill_between(ddqn_seed3["eval_steps"], ddqn_bias_mean - ddqn_bias_std, ddqn_bias_mean + ddqn_bias_std, alpha=0.2)
plt.plot(duel_seed3["eval_steps"], duel_bias_mean, label="Dueling DQN")
plt.fill_between(duel_seed3["eval_steps"], duel_bias_mean - duel_bias_std, duel_bias_mean + duel_bias_std, alpha=0.2)

plt.ylabel("Mean Q-Value Estimation Bias")
plt.title("Maximization Bias during Evaluation")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

common_steps = np.arange(0, 2_000_001, 1000)
window = 100

algorithms = {
    "dqn": "DQN",
    "ddqn": "Double DQN",
    "duel": "Dueling DQN"
}

plt.figure(figsize=(10, 6))

for algorithm, label in algorithms.items():
    runs = []

    for seed in range(2,5):
        data = np.load(f"results/{algorithm}_seed{seed}.npz")
        steps = data["episode_steps"]
        durations = np.diff(steps, prepend=0)
        smoothed = np.convolve(
            durations,
            np.ones(window) / window,
            mode="valid"
        )
        interpolated = np.interp(
            common_steps,
            steps[window - 1:],
            smoothed,
            left=np.nan,
            right=np.nan
        )
        runs.append(interpolated)

    runs = np.array(runs)
    valid = np.all(np.isfinite(runs), axis=0)
    mean = np.mean(runs[:, valid], axis=0)
    std = np.std(runs[:, valid], axis=0)
    plt.plot(common_steps[valid], mean, label=label)
    plt.fill_between(
        common_steps[valid],
        mean - std,
        mean + std,
        alpha=0.15
    )

plt.xlabel("Environment Steps")
plt.ylabel("Mean Episode Duration (Steps)")
plt.title("Episode Duration Over Training")
plt.legend()
plt.show()

import pandas as pd

results = {}

for algorithm, label in algorithms.items():
    metrics = []
    for seed in range(2,5):
        data = np.load(f"results/{algorithm}_seed{seed}.npz")
        eval_returns = data["eval_returns"]
        durations = np.diff(data["episode_steps"], prepend=0)
        metrics.append([
            np.max(eval_returns),
            np.max(durations),
            np.mean(durations[-100:]),
            np.mean(eval_returns[-10:])
        ])

    metrics = np.array(metrics)
    means = np.mean(metrics, axis=0)
    stds = np.std(metrics, axis=0, ddof=1)

    results[label] = [
        f"{mean:.2f} ± {std:.2f}"
        for mean, std in zip(means, stds)
    ]

table = pd.DataFrame(
    results,
    index=[
        "Max Evaluation Return",
        "Longest Episode",
        "Average Ep. Length (last 100)",
        "Average Evaluation Return (last 10)"
    ]
)

print(table.to_string())

if __name__ == "__main__":
    plt.show()