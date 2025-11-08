"""Visualize policy consistency test results.

This script loads consistency test results and generates comparison plots
showing trajectory differences across multiple rollouts.
"""

import json
import os
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np


@click.command()
@click.option("--results-json", required=True, help="Path to the consistency test results JSON file")
@click.option("--trajectories-npz", required=True, help="Path to the trajectories NPZ file")
@click.option("--output-dir", required=True, help="Directory to save visualization outputs")
def visualize_consistency(results_json: str, trajectories_npz: str, output_dir: str):
    """Visualize policy consistency test results.

    Args:
        results_json: Path to the JSON file containing consistency test results
        trajectories_npz: Path to the NPZ file containing all rollout trajectories
        output_dir: Directory to save visualization outputs
    """
    print(f"\n=== Visualizing Policy Consistency Results ===")
    print(f"Loading results from: {results_json}")
    print(f"Loading trajectories from: {trajectories_npz}")

    # Load results
    with open(results_json, "r") as f:
        results = json.load(f)

    # Load trajectories
    trajectories_data = np.load(trajectories_npz)
    all_trajectories = trajectories_data["trajectories"]  # Shape: (num_rollouts, rollout_steps, action_dim)

    os.makedirs(output_dir, exist_ok=True)

    # Extract key information
    num_rollouts = results["num_rollouts"]
    rollout_steps = results["rollout_steps"]
    action_dim = results["action_dim"]
    capture_step = results["capture_step"]

    print(f"\nResults summary:")
    print(f"  Number of rollouts: {num_rollouts}")
    print(f"  Steps per rollout: {rollout_steps}")
    print(f"  Action dimensions: {action_dim}")
    print(f"  Capture step: {capture_step}")
    print(f"  Overall mean std: {results['overall_mean_std']:.6f}")
    print(f"  Overall max std: {results['overall_max_std']:.6f}")
    print(f"  Overall mean pairwise distance: {results['overall_mean_pairwise_distance']:.6f}")
    print(f"  Overall max pairwise distance: {results['overall_max_pairwise_distance']:.6f}")

    # Create visualizations
    timestep_stats = results["timestep_statistics"]

    # Define a colorblind-friendly color palette for different rollouts
    # Using a palette inspired by Wong (2011) colorblind-safe colors
    base_colors = [
        "#0173B2",  # Blue
        "#DE8F05",  # Orange
        "#029E73",  # Green
        "#CC78BC",  # Purple
        "#CA9161",  # Brown
        "#ECE133",  # Yellow
        "#56B4E9",  # Light blue
        "#949494",  # Gray
    ]
    # Extend if we have more rollouts than colors
    while len(base_colors) < num_rollouts:
        base_colors.extend(base_colors)
    colors = base_colors[:num_rollouts]

    # Plot mean action with all individual trajectories
    # Each trajectory in different color, mean as black dotted line, std as light background
    print("\n1. Plotting trajectories with mean and standard deviation...")
    ncols = 2
    nrows = (action_dim + 1) // 2  # Ceiling division
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows), sharex=True)

    # Handle different subplot configurations
    if action_dim == 1:
        axes = np.array([[axes]])
    elif action_dim == 2:
        axes = axes.reshape(1, 2)
    elif nrows == 1:
        axes = axes.reshape(1, -1)

    # Flatten for easier iteration
    axes_flat = axes.flatten()

    for dim in range(action_dim):
        ax = axes_flat[dim]

        # Plot mean and std first (in background)
        means = [stat["mean"][dim] for stat in timestep_stats]
        stds = [stat["std"][dim] for stat in timestep_stats]
        timesteps = [stat["timestep"] for stat in timestep_stats]

        # Plot std as light gray background
        ax.fill_between(
            timesteps,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.2,
            color="gray",
            label="±1 std",
            zorder=1,
        )

        # Plot individual trajectories in different colors
        for rollout_idx in range(num_rollouts):
            ax.plot(
                all_trajectories[rollout_idx, :, dim],
                color=colors[rollout_idx],
                linewidth=1.5,
                alpha=0.7,
                label=f"Rollout {rollout_idx}" if dim == 0 else None,
                zorder=5,
            )

        # Plot mean as black dotted line on top
        ax.plot(timesteps, means, "k--", linewidth=1.8, label="Mean", zorder=10)

        ax.set_ylabel(f"Action dim {dim}", fontsize=11)
        if dim == 0:
            ax.legend(loc="best", fontsize=9, ncol=1)
        ax.grid(True, alpha=0.3)

        # Set x-label for bottom row
        if dim >= action_dim - ncols:
            ax.set_xlabel("Timestep", fontsize=11)

    # Hide unused subplots
    for dim in range(action_dim, len(axes_flat)):
        axes_flat[dim].axis("off")

    plt.suptitle(f"Mean Action with Individual Trajectories - {num_rollouts} rollouts", fontsize=14, y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mean_with_trajectories.png"), dpi=150)
    plt.close()
    print(f"   Saved: mean_with_trajectories.png")

    # 2. Plot standard deviation over time per action dimension (all in one plot)
    print("2. Plotting standard deviation over time per joint...")
    fig, ax = plt.subplots(figsize=(14, 6))

    timesteps = [stat["timestep"] for stat in timestep_stats]

    # Use base_colors extended to cover all action dimensions
    action_colors = base_colors[:action_dim]

    # Plot std for each action dimension with different colors
    for dim in range(action_dim):
        stds = [stat["std"][dim] for stat in timestep_stats]
        ax.plot(timesteps, stds, color=action_colors[dim], linewidth=2.0, label=f"Action dim {dim}", alpha=0.8)

    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Standard Deviation", fontsize=11)
    ax.set_title("Action Standard Deviation Over Time", fontsize=13)
    ax.legend(fontsize=10, loc="best", ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "action_std_over_time.png"), dpi=150)
    plt.close()
    print(f"   Saved: action_std_over_time.png")

    # 3. Plot trajectory divergence (pairwise distances over time)
    print("3. Plotting trajectory divergence...")
    fig, ax = plt.subplots(figsize=(14, 6))

    timesteps = [stat["timestep"] for stat in timestep_stats]
    mean_dists = [stat["pairwise_distances_mean"] for stat in timestep_stats]
    max_dists = [stat["pairwise_distances_max"] for stat in timestep_stats]
    min_dists = [stat["pairwise_distances_min"] for stat in timestep_stats]

    # Use colorblind-friendly colors
    ax.fill_between(timesteps, min_dists, max_dists, alpha=0.2, color="#949494", zorder=1)
    ax.plot(timesteps, mean_dists, color="#0173B2", linewidth=2.0, label="Mean", zorder=10)
    ax.plot(timesteps, max_dists, color="#DE8F05", linewidth=1.5, linestyle="--", label="Max", alpha=0.8, zorder=5)
    ax.plot(timesteps, min_dists, color="#029E73", linewidth=1.5, linestyle="--", label="Min", alpha=0.8, zorder=5)

    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("L2 Distance", fontsize=11)
    ax.set_title("Trajectory Divergence", fontsize=13)
    ax.legend(fontsize=10, loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "trajectory_divergence.png"), dpi=150)
    plt.close()
    print(f"   Saved: trajectory_divergence.png")


if __name__ == "__main__":
    visualize_consistency()
