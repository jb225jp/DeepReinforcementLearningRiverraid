"""
Main training script for running multiple experiments across all algorithms.

This script runs 3 experiments for each algorithm (DDQN, PPO, SAC) with 3000 episodes each.
Results are saved to results/ directory.

Usage:
    python main_training.py
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime
from environment import create_env
from algorithms.ddqn import DDQNAgent
from algorithms.ppo import PPOAgent
from algorithms.sac import DiscreteSacAgent


def compute_ma10(returns):
    """Compute moving average over last 10 episodes"""
    if len(returns) < 10:
        return None
    return np.mean(returns[-10:])


def train_ddqn_experiment(experiment_num, num_episodes=3000):
    """Train DDQN agent for one experiment"""

    print(f"\n{'=' * 80}")
    print(f"DDQN - Experiment {experiment_num}/3 (IMPALA CNN, {num_episodes} episodes)")
    print(f"{'=' * 80}\n")

    env = create_env()
    action_dim = env.action_space.n
    state_dim = env.observation_space.shape[0]

    agent = DDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        batch_size=64,
        lr=1e-4,
        architecture='impala'
    )

    returns = []
    ma10_values = []
    count = 0

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        eps = agent.eps_decay(t=episode)

        while not done:
            action = agent.action_selection(state, eps)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.buffer.add(state, action, reward, next_state, terminated)
            count += 1

            # Update every 4 steps
            if count % 4 == 0:
                loss = agent.update_network()
                agent.soft_update(0.005)

            done = terminated or truncated
            episode_reward += reward
            state = next_state

        returns.append(episode_reward)
        ma10 = compute_ma10(returns)
        ma10_values.append(ma10 if ma10 is not None else np.nan)

        # Logging every 50 episodes
        if (episode + 1) % 50 == 0:
            ma10_str = f"{ma10:.2f}" if ma10 is not None else "N/A"
            print(f"Ep {episode + 1}/{num_episodes} | "
                  f"Reward: {episode_reward:.2f} | "
                  f"MA10: {ma10_str} | "
                  f"Epsilon: {eps:.3f}")

    env.close()

    # Save results
    df = pd.DataFrame({
        'episode': np.arange(1, num_episodes + 1),
        'reward': returns,
        'ma10': ma10_values
    })
    csv_path = f"results/ddqn_experiment_{experiment_num}.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Experiment {experiment_num} complete! Data saved to {csv_path}")

    return returns, ma10_values


def train_ppo_experiment(experiment_num, num_episodes=3000):
    """Train PPO agent for one experiment"""

    print(f"\n{'=' * 80}")
    print(f"PPO - Experiment {experiment_num}/3 (Impala CNN, {num_episodes} episodes)")
    print(f"{'=' * 80}\n")

    env = create_env()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        architecture='impala',
        actor_lr=2e-4,
        critic_lr=1e-3,
        clip_gradients=True
    )

    rewards_history = []
    ma10_values = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action, value, log_prob = agent.sample_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.memory.store(state, action, log_prob, value, reward, terminated)

            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)
        ma10 = compute_ma10(rewards_history)
        ma10_values.append(ma10 if ma10 is not None else np.nan)
        A_Loss, C_Loss = agent.update()

        # Logging every 50 episodes
        if (episode + 1) % 50 == 0:
            ma10_str = f"{ma10:.2f}" if ma10 is not None else "N/A"
            print(f"Ep {episode + 1}/{num_episodes} | "
                  f"Reward: {total_reward:.2f} | "
                  f"MA10: {ma10_str}")

    env.close()

    # Save results
    df = pd.DataFrame({
        'episode': np.arange(1, num_episodes + 1),
        'reward': rewards_history,
        'ma10': ma10_values
    })
    csv_path = f"results/ppo_experiment_{experiment_num}.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Experiment {experiment_num} complete! Data saved to {csv_path}")

    return rewards_history, ma10_values


def train_sac_experiment(experiment_num, num_episodes=3000):
    """Train SAC agent for one experiment"""

    print(f"\n{'=' * 80}")
    print(f"SAC - Experiment {experiment_num}/3 (IMPALA CNN, {num_episodes} episodes)")
    print(f"{'=' * 80}\n")

    env = create_env()
    num_actions = env.action_space.n

    agent = DiscreteSacAgent(
        num_actions=num_actions,
        lr=3e-4,
        gamma=0.99,
        buffer_size=100000,
        batch_size=64,
        tau_soft_update=0.005,
        target_entropy_scale=0.89,
        alpha_lr=1e-4,
        initial_alpha=0.2,
        alpha_min=0.01,
        hidden_dim=512,
        use_impala_cnn=True,
        share_encoder=False
    )

    returns = []
    ma10_values = []
    total_steps = 0
    warmup_steps = 10000
    update_freq = 4
    updates_per_step = 1

    for episode in range(num_episodes):
        state, _ = env.reset()
        state = np.array(state)
        episode_return = 0

        while True:
            action = agent.sample_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = np.array(next_state)
            episode_return += reward

            clipped_reward = np.clip(reward, -1.0, 1.0)
            agent.memory.add(state, action, clipped_reward, next_state, terminated)

            if total_steps >= warmup_steps and total_steps % update_freq == 0:
                for _ in range(updates_per_step):
                    agent.update()

            state = next_state
            total_steps += 1

            if terminated or truncated:
                break

        returns.append(episode_return)
        ma10 = compute_ma10(returns)
        ma10_values.append(ma10 if ma10 is not None else np.nan)

        # Logging every 50 episodes
        if (episode + 1) % 50 == 0:
            ma10_str = f"{ma10:.2f}" if ma10 is not None else "N/A"
            alpha_str = f"{agent.alpha:.3f}"
            print(f"Ep {episode + 1}/{num_episodes} | "
                  f"Ret: {episode_return:.2f} | "
                  f"MA10: {ma10_str} | "
                  f"α: {alpha_str}")

    env.close()

    # Save results
    df = pd.DataFrame({
        'episode': np.arange(1, num_episodes + 1),
        'reward': returns,
        'ma10': ma10_values
    })
    csv_path = f"results/sac_experiment_{experiment_num}.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Experiment {experiment_num} complete! Data saved to {csv_path}")

    return returns, ma10_values


def main():
    """Main training loop running all experiments"""

    start_time = datetime.now()
    print(f"\n{'=' * 80}")
    print(f"Starting Main Training Pipeline")
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 80}")
    print(f"Configuration:")
    print(f"  - Algorithms: DDQN (IMPALA), PPO (Impala), SAC (IMPALA)")
    print(f"  - Episodes per experiment: 3000")
    print(f"  - Experiments per algorithm: 3")
    print(f"  - Total experiments: 9")
    print(f"{'=' * 80}\n")

    # Ensure output directory exists
    os.makedirs("results", exist_ok=True)

    # Run DDQN experiments
    print("\n" + "=" * 80)
    print("Phase 1/3: Training DDQN")
    print("=" * 80)
    for exp in range(1, 4):
        train_ddqn_experiment(exp)

    # Run PPO experiments
    print("\n" + "=" * 80)
    print("Phase 2/3: Training PPO")
    print("=" * 80)
    for exp in range(1, 4):
        train_ppo_experiment(exp)

    # Run SAC experiments
    print("\n" + "=" * 80)
    print("Phase 3/3: Training SAC")
    print("=" * 80)
    for exp in range(1, 4):
        train_sac_experiment(exp)

    # Final summary
    end_time = datetime.now()
    duration = end_time - start_time

    print(f"\n{'=' * 80}")
    print(f"All Training Complete!")
    print(f"{'=' * 80}")
    print(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {duration}")
    print(f"Results saved to: results/")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
