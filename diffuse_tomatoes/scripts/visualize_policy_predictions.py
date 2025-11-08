"""Visualize policy predictions from consistency tests.

This script loads policy predictions (full action sequences) from consistency tests
and generates visualizations showing how the predicted action sequences differ across rollouts.
"""

import json
import os
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np


@click.command()
@click.option("--results-json", required=True, help="Path to the consistency test results JSON file")
@click.option("--predictions-npz", required=True, help="Path to the predictions NPZ file")
@click.option("--trajectories-npz", required=True, help="Path to the trajectories NPZ file (executed actions)")
@click.option("--output-dir", required=True, help="Directory to save visualization outputs")
@click.option("--prediction-interval", default=5, help="Show predictions every N steps in individual rollout plots")
def visualize_predictions(
    results_json: str, predictions_npz: str, trajectories_npz: str, output_dir: str, prediction_interval: int
):
    """Visualize policy predictions from consistency tests.

    Args:
        results_json: Path to the JSON file containing consistency test results
        predictions_npz: Path to the NPZ file containing all policy predictions
        trajectories_npz: Path to the NPZ file containing executed actions
        output_dir: Directory to save visualization outputs
        prediction_interval: Show predictions every N steps in individual rollout plots
    """
    print(f"\n=== Visualizing Policy Predictions ===")
    print(f"Loading results from: {results_json}")
    print(f"Loading predictions from: {predictions_npz}")

    # Load results
    with open(results_json, "r") as f:
        results = json.load(f)

    # Load predictions
    predictions_data = np.load(predictions_npz, allow_pickle=True)
    all_predictions = predictions_data["predictions"]  # List of predictions per rollout

    # Load trajectories (executed actions)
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

    # Determine prediction shape
    # all_predictions[rollout_idx][step_idx] gives the prediction at that step
    # For diffusion policies, this is shape (action_horizon, action_dim)
    first_prediction = all_predictions[0][0]
    if first_prediction.ndim == 2:
        action_horizon = first_prediction.shape[0]
        print(f"  Action horizon: {action_horizon}")
    else:
        action_horizon = 1
        print(f"  Single-step predictions (no action horizon)")

    # Plot individual rollouts with predictions overlaid
    # This shows executed actions as a solid line and predicted sequences at regular intervals
    print("\nPlotting individual rollouts with prediction overlays...")

    rollout_dir = os.path.join(output_dir, "individual_rollouts")
    os.makedirs(rollout_dir, exist_ok=True)

    for rollout_idx in range(num_rollouts):
        ncols = 2
        nrows = (action_dim + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4 * nrows))

        if action_dim == 1:
            axes = np.array([[axes]])
        elif action_dim == 2:
            axes = axes.reshape(1, 2)
        elif nrows == 1:
            axes = axes.reshape(1, -1)

        axes_flat = axes.flatten()

        for dim in range(action_dim):
            ax = axes_flat[dim]

            # Plot executed actions as solid line
            executed_actions = all_trajectories[rollout_idx, :, dim]
            timesteps = np.arange(rollout_steps)
            ax.plot(
                timesteps,
                executed_actions,
                color="#0173B2",
                linewidth=2.5,
                label="Executed actions",
                zorder=10,
            )

            # Overlay predicted sequences at regular intervals
            if action_horizon > 1:
                # Select timesteps to show predictions
                prediction_steps = list(range(0, rollout_steps, prediction_interval))

                # Use a colormap for predictions at different timesteps
                cmap = plt.cm.get_cmap("viridis")
                norm = plt.Normalize(vmin=0, vmax=rollout_steps - 1)

                for i, step in enumerate(prediction_steps):
                    prediction = all_predictions[rollout_idx][step]
                    pred_sequence = prediction[:, dim]

                    # Future timesteps relative to current step
                    future_timesteps = np.arange(step, min(step + len(pred_sequence), rollout_steps))
                    pred_to_plot = pred_sequence[: len(future_timesteps)]

                    # Color based on when the prediction was made
                    color = cmap(norm(step))

                    ax.plot(
                        future_timesteps,
                        pred_to_plot,
                        color=color,
                        linewidth=1.5,
                        alpha=0.6,
                        linestyle="--",
                        label=f"Pred @ t={step}" if i < 5 else None,  # Only label first few
                        zorder=5,
                    )

                    # Mark the prediction origin
                    ax.scatter(
                        step,
                        executed_actions[step],
                        color=color,
                        s=50,
                        alpha=0.8,
                        zorder=15,
                        edgecolors="white",
                        linewidths=0.5,
                    )

            ax.set_ylabel(f"Action dim {dim}", fontsize=11)
            ax.set_xlabel("Timestep", fontsize=11)
            ax.set_title(f"Action Dimension {dim}", fontsize=12)
            if dim == 0:
                ax.legend(loc="best", fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for dim in range(action_dim, len(axes_flat)):
            axes_flat[dim].axis("off")

        plt.suptitle(f"Rollout {rollout_idx}: Executed Actions + Predicted Sequences", fontsize=14, y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(rollout_dir, f"rollout_{rollout_idx:02d}.png"), dpi=150)
        plt.close()

    print(f"   Saved {num_rollouts} individual rollout plots to {rollout_dir}/")

    print(f"\n=== Visualization Complete ===")
    print(f"All plots saved to: {output_dir}")


if __name__ == "__main__":
    visualize_predictions()
