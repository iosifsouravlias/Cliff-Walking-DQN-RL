import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO

def evaluate(model, env, episodes=200, max_steps=500):
    returns = []
    lengths = []
    cliff_falls = 0
    successes = 0

    for _ in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0
        fell = False
        terminated = False

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, _ = env.step(int(action))
            total_reward += reward
            steps += 1

            if reward == -100:
                fell = True

            terminated = term
            done = term or trunc

            # ✅ Safety stop για να μην κολλήσει ποτέ
            if done or steps >= max_steps:
                break

        returns.append(total_reward)
        lengths.append(steps)

        if terminated:
            successes += 1
        if fell:
            cliff_falls += 1

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": successes / episodes,
        "no_cliff_rate": 1 - cliff_falls / episodes
    }

def main():
    env = gym.make("CliffWalking-v1")

    print("=== DQN Evaluation ===")
    dqn = DQN.load("models/dqn_cliff_final.zip")
    dqn_metrics = evaluate(dqn, env)
    for k, v in dqn_metrics.items():
        print(f"{k}: {v}")

    print("\n=== PPO Evaluation ===")
    ppo = PPO.load("models/ppo_cliff_final.zip")
    ppo_metrics = evaluate(ppo, env)
    for k, v in ppo_metrics.items():
        print(f"{k}: {v}")

    env.close()

if __name__ == "__main__":
    main()
