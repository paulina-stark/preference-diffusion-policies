#!/usr/bin/env python3
"""Plot trajectory comparison between failed original episode and successful rollout."""

import numpy as np
import matplotlib.pyplot as plt
import zarr
import sys
import os
import json

if len(sys.argv) < 2:
    print("Usage: python plot_trajectory_comparison.py <pair_directory>")
    print("Example: python plot_trajectory_comparison.py inconsistent_pair_ep102_step99")
    sys.exit(1)

pair_dir = sys.argv[1]

# Load successful rollout trajectory
successful_traj_path = os.path.join(pair_dir, "successful_trajectories.npz")
successful_data = np.load(successful_traj_path, allow_pickle=True)
successful_traj = successful_data['trajectories'][0]  # Shape: (rollout_steps, action_dim)

# Load failed original episode
failed_zarr_path = os.path.join(pair_dir, "failed_rollout_original.zarr")
with zarr.ZipStore(failed_zarr_path, mode='r') as zip_store:
    root = zarr.open(zip_store, mode='r')
    data_group = root['data']
    episode_ends = root['meta']['episode_ends'][:]
    episode_end = int(episode_ends[0])
    failed_traj = data_group['action'][:episode_end]

# Read metadata to get capture step
metadata_path = os.path.join(pair_dir, "metadata.json")
with open(metadata_path, 'r') as f:
    metadata = json.load(f)
capture_step = metadata['capture_step']

print(f"Capture step: {capture_step}")
print(f"Failed original trajectory: {failed_traj.shape}")
print(f"Successful rollout trajectory: {successful_traj.shape}")

# Get action dimension
action_dim = failed_traj.shape[1]
joint_names = [f"Joint {i}" for i in range(action_dim - 1)] + ["Gripper"]

# Create figure with subplots for each joint
fig, axes = plt.subplots(action_dim, 1, figsize=(12, 2*action_dim), sharex=True)
if action_dim == 1:
    axes = [axes]

for i, ax in enumerate(axes):
    # Plot failed original (full trajectory)
    ax.plot(failed_traj[:, i], label='Failed Original', alpha=0.7, linewidth=2, color='tab:red')

    # Plot successful rollout (starting from capture step)
    rollout_steps = min(len(successful_traj), len(failed_traj) - capture_step)
    x_rollout = np.arange(capture_step, capture_step + rollout_steps)
    ax.plot(x_rollout, successful_traj[:rollout_steps, i],
            label='Successful Rollout', alpha=0.7, linewidth=2, linestyle='--', color='tab:green')

    # Mark capture point
    ax.axvline(x=capture_step, color='black', linestyle=':', alpha=0.5, linewidth=1.5, label='Capture Point')

    ax.set_ylabel(joint_names[i], fontsize=10)
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend(loc='upper right', fontsize=9)

axes[-1].set_xlabel('Step', fontsize=10)
axes[0].set_title(f'Trajectory Comparison: {os.path.basename(pair_dir)}', fontsize=12, fontweight='bold')

plt.tight_layout()

# Save plot
output_path = os.path.join(pair_dir, "trajectory_comparison.png")
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved to: {output_path}")
