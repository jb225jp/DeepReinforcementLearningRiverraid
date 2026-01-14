"""
Visualization script for main training results.

Creates 4 plots:
1. SAC - all 3 runs
2. PPO - all 3 runs
3. DDQN - all 3 runs
4. Comparison - average across runs for all algorithms
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


def plot_algorithm_runs(algo_name, colors):
    """Plot all 3 runs for a single algorithm"""

    fig, ax = plt.subplots(figsize=(10, 6))

    # Load and plot all 3 experiments
    for exp in range(1, 4):
        csv_path = f"{algo_name}_experiment_{exp}.csv"

        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping...")
            continue

        df = pd.read_csv(csv_path)
        ax.plot(df['episode'], df['ma10'],
               linewidth=2,
               label=f'Run {exp}',
               color=colors[exp - 1])

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('MA10 Reward', fontsize=12)
    ax.set_title(f'{algo_name.upper()} - All Runs', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = f"{algo_name}_all_runs.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()


def plot_comparison():
    """Plot mean performance comparison across all algorithms"""

    fig, ax = plt.subplots(figsize=(12, 6))

    algorithms = ['ddqn', 'ppo', 'sac']
    colors = {'ddqn': 'purple', 'ppo': 'orange', 'sac': 'red'}

    for algo in algorithms:
        # Load all 3 experiments
        all_ma10 = []
        for exp in range(1, 4):
            csv_path = f"{algo}_experiment_{exp}.csv"

            if not os.path.exists(csv_path):
                print(f"Warning: {csv_path} not found, skipping {algo}...")
                continue

            df = pd.read_csv(csv_path)
            all_ma10.append(df['ma10'].values)

        if len(all_ma10) == 0:
            continue

        # Compute mean across runs
        mean_ma10 = np.mean(all_ma10, axis=0)
        episodes = np.arange(1, len(mean_ma10) + 1)

        ax.plot(episodes, mean_ma10,
               linewidth=2.5,
               color=colors[algo],
               label=f'{algo.upper()}')

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('MA10 Reward (Mean)', fontsize=12)
    ax.set_title('Algorithm Comparison - Mean Performance', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = "comparison_mean.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()


def main():
    """Generate all visualization plots"""

    print(f"\n{'=' * 60}")
    print("Generating Visualization Plots")
    print(f"{'=' * 60}\n")

    # Check if we're in the right directory
    if not os.path.exists("ddqn_experiment_1.csv"):
        print("Error: CSV files not found in current directory.")
        print("Please run this script from the results/ directory.")
        return

    # Plot individual algorithms
    print("Creating individual algorithm plots...")
    # All algorithms use same colors: purple (run 1), yellow (run 2), green (run 3)
    run_colors = ['purple', 'gold', 'green']
    plot_algorithm_runs('ddqn', run_colors)
    plot_algorithm_runs('ppo', run_colors)
    plot_algorithm_runs('sac', run_colors)

    # Plot comparison
    print("\nCreating comparison plot...")
    plot_comparison()

    print(f"\n{'=' * 60}")
    print("All plots generated successfully!")
    print(f"{'=' * 60}\n")
    print("Generated files:")
    print("  - ddqn_all_runs.png")
    print("  - ppo_all_runs.png")
    print("  - sac_all_runs.png")
    print("  - comparison_mean.png")
    print()


if __name__ == "__main__":
    main()
