"""Test policy consistency by rolling out multiple times from the same starting point.

This script has two modes:

1. Record mode: Records a full episode with all observations needed for policy replay
2. Test mode: Replays from a specific step multiple times to test consistency
"""

import json
import os
from importlib import import_module

import click
import gymnasium as gym
import numpy as np
import yaml
import zarr
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs

from diffuse_tomatoes.common.env_state import EnvState
from diffuse_tomatoes.policies.base_policy import BasePolicy
from diffuse_tomatoes.runner.rollout_runner import rollout_runner

register_codecs()


def test_consistency_from_step(
    zarr_path: str,
    capture_step: int,
    policy_class: str,
    policy_config: dict,
    env_class: str,
    env_config: dict,
    device: str,
    num_rollouts: int,
    rollout_steps: int,
    output_dir: str,
    desired_control_frequency: float = 60.0,
    save_videos: bool = True,
):
    """Test policy consistency by rolling out multiple times from a captured step.

    Args:
        zarr_path: Path to recorded episode zarr file
        capture_step: Step index to capture state from and start rollouts
        policy_class: Fully qualified policy class name
        policy_config: Policy configuration dict
        env_class: Fully qualified environment class name
        env_config: Environment configuration dict
        device: Device to run policy on
        num_rollouts: Number of rollout repetitions
        rollout_steps: Number of steps per rollout
        output_dir: Directory to save results
        desired_control_frequency: Control frequency in Hz
        save_videos: Whether to save videos of rollouts
    """
    print("\n=== Testing Policy Consistency ===")
    print(f"Loading episode from {zarr_path}")

    # Load recorded episode
    with zarr.ZipStore(zarr_path, mode="r") as zip_store:
        root = zarr.open(zip_store, mode="r")

        # ReplayBuffer stores data under 'data' group
        data_group = root["data"]

        # ReplayBuffer stores episodes with episode indices in 'meta/episode_ends'
        # For a single episode recording, we want episode 0
        episode_ends = root["meta"]["episode_ends"][:]
        if len(episode_ends) == 0:
            raise ValueError(
                f"No episodes found in {zarr_path}. "
                "The file may have been created with the old record_episode function. "
                "Please re-record using the updated script."
            )
        episode_start = 0
        episode_end = int(episode_ends[0])  # First episode

        # Load all data for the first episode
        episode_data = {}
        for key in data_group.keys():
            episode_data[key] = data_group[key][episode_start:episode_end]

        # Load initial state from consistency_meta group
        meta_group = root["consistency_meta"]
        state_dict = {key: meta_group[key][:] for key in meta_group.keys()}
        initial_state = EnvState.from_dict(state_dict)

    attachment_summary = {k: v["attached"] for k, v in initial_state.attachments.items()}
    print(
        f"Loaded initial MuJoCo state (qpos shape: {initial_state.qpos.shape}, qvel shape: {initial_state.qvel.shape})"
    )
    print(f"Loaded attachment states for {len(initial_state.attachments)} branches: {attachment_summary}")

    total_steps = len(episode_data["action"])
    print(f"Episode has {total_steps} steps")

    if capture_step >= total_steps:
        raise ValueError(f"Capture step {capture_step} >= total steps {total_steps}")

    print(f"Capturing state at step {capture_step}")
    print(f"Will run {num_rollouts} rollouts of {rollout_steps} steps each")

    # Load environment
    env_module, env_cls = env_class.rsplit(":", 1)

    # Calculate control parameters
    sim_timestep = 0.002  # Default, will be updated from env
    sim_substeps = max(1, int(round((1.0 / desired_control_frequency) / sim_timestep)))
    actual_control_dt = sim_substeps * sim_timestep
    actual_control_frequency = 1.0 / actual_control_dt

    os.makedirs(output_dir, exist_ok=True)

    # Create environment ONCE and reuse it for all rollouts
    # This avoids MuJoCo renderer context issues
    print("\nInitializing environment and policy...")
    base_env: gym.Env = getattr(import_module(env_module), env_cls)(render_mode="rgb_array", **env_config)
    base_env.set_nstep(sim_substeps)
    env = base_env

    # Call reset once to initialize internal state (like _episode_id)
    # We'll override the state immediately after
    _, _ = env.reset()

    # Create policy ONCE
    policy_module, policy_cls = policy_class.rsplit(":", 1)
    policy: BasePolicy = getattr(import_module(policy_module), policy_cls)(**policy_config)
    policy.to(device)

    # Prepare the capture state by replaying to capture_step once
    print(f"\nPreparing capture state by replaying to step {capture_step}...")

    # Restore the EXACT initial state from the recorded episode
    initial_state.restore_to_env(base_env)

    # Get the observation after restoring state
    obs = base_env._get_obs()

    # Force an initial render to ensure renderer is initialized
    _ = base_env.render()

    # Reset policy state before warming up
    policy.reset()

    # Replay the recorded actions up to capture_step
    print(f"  Replaying recorded actions to step {capture_step}...")
    for step in range(capture_step):
        # Warm up policy with current observation from environment
        _ = policy(obs)

        # Step environment with recorded action
        action = episode_data["action"][step]
        obs, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            print(f"  Warning: Episode terminated during replay at step {step}")
            break

    # After replay, environment is at the state where observation[capture_step] was recorded
    # Capture this state for reuse in all rollouts
    capture_state = EnvState.from_env(base_env, include_visual=True)
    print(f"  Captured state at step {capture_step}")
    attachment_summary = {k: v["attached"] for k, v in capture_state.attachments.items()}
    print(f"    Attachment states: {attachment_summary}")

    # Store all rollout trajectories (executed actions)
    all_trajectories = []
    # Store all rollout predictions (full policy predictions)
    all_predictions = []

    # Run consistency test rollouts
    for rollout_idx in range(num_rollouts):
        print(f"\nRollout {rollout_idx + 1}/{num_rollouts}")

        # Restore to the captured state at capture_step
        capture_state.restore_to_env(base_env)

        # Reset policy state before warming up
        policy.reset()

        # Warm up the policy with the same observation history from recorded data
        # We feed the recorded observations directly without stepping the environment
        # to avoid any state changes during warm-up
        print(f"  Warming up policy with recorded observations up to step {capture_step}...")
        for step in range(capture_step + 1):  # +1 to include capture_step observation
            # Build observation dict from recorded data
            warmup_obs = {}
            for key in episode_data.keys():
                if key not in ["action", "action.robot0_joints_pos"]:
                    warmup_obs[key] = episode_data[key][step]
            _ = policy(warmup_obs)

        # Get live observation from the environment for the consistency test
        # This ensures camera images match the current physics state
        obs = base_env._get_obs()

        print(f"  Starting consistency test rollout...")

        # Now run the consistency test from this point
        trajectory = []

        # Collect frames for video if requested
        if save_videos:
            import imageio

            frames = []

        # Store policy predictions (full action sequences if available)
        predictions = []

        for step in range(rollout_steps):
            action = policy(obs)
            trajectory.append(action.copy())

            # Try to capture the full policy prediction if available
            # For diffusion policies, this would be the full action sequence
            if hasattr(policy, "_last_action") and policy._last_action is not None:
                # Store the full predicted action sequence
                predictions.append(policy._last_action.cpu().numpy().copy())
            else:
                # Fallback: just store the single action
                predictions.append(action.copy())

            obs, _, terminated, truncated, _ = env.step(action)

            # Capture frame for video
            if save_videos:
                frame = base_env.render()
                if frame is not None:
                    frames.append(frame)
                else:
                    print(f"  Warning: render() returned None at step {step}")

            if terminated or truncated:
                print(f"  Episode terminated at step {step}/{rollout_steps}")
                # Pad with last action if terminated early
                while len(trajectory) < rollout_steps:
                    trajectory.append(action.copy())
                break

        all_trajectories.append(np.array(trajectory))
        all_predictions.append(predictions)

        # Save video for this rollout
        if save_videos and len(frames) > 0:
            video_folder = os.path.join(output_dir, "videos")
            os.makedirs(video_folder, exist_ok=True)
            video_path = os.path.join(video_folder, f"rollout_{rollout_idx}.mp4")
            imageio.mimsave(video_path, frames, fps=30)
            print(f"   Completed rollout {rollout_idx + 1} - saved video with {len(frames)} frames to {video_path}")
        else:
            print(f"   Completed rollout {rollout_idx + 1}")

    # Close environment after all rollouts
    env.close()

    # Compute statistics
    print("\n=== Computing Statistics ===")
    all_trajectories = np.array(all_trajectories)  # Shape: (num_rollouts, rollout_steps, action_dim)

    # Compute per-timestep statistics
    timestep_stats = []
    for t in range(rollout_steps):
        actions_at_t = all_trajectories[:, t, :]  # Shape: (num_rollouts, action_dim)

        mean_action = np.mean(actions_at_t, axis=0)
        std_action = np.std(actions_at_t, axis=0)

        # Compute pairwise L2 distances
        pairwise_distances = []
        for i in range(num_rollouts):
            for j in range(i + 1, num_rollouts):
                dist = np.linalg.norm(actions_at_t[i] - actions_at_t[j])
                pairwise_distances.append(dist)

        timestep_stats.append(
            {
                "timestep": t,
                "mean": mean_action.tolist(),
                "std": std_action.tolist(),
                "pairwise_distances_mean": float(np.mean(pairwise_distances)) if pairwise_distances else 0.0,
                "pairwise_distances_max": float(np.max(pairwise_distances)) if pairwise_distances else 0.0,
                "pairwise_distances_min": float(np.min(pairwise_distances)) if pairwise_distances else 0.0,
            }
        )

    # Overall statistics
    all_stds = np.array([s["std"] for s in timestep_stats])
    all_pairwise = [s["pairwise_distances_mean"] for s in timestep_stats]

    results = {
        "zarr_path": zarr_path,
        "capture_step": capture_step,
        "num_rollouts": num_rollouts,
        "rollout_steps": rollout_steps,
        "action_dim": all_trajectories.shape[2],
        "timestep_statistics": timestep_stats,
        "overall_mean_std": float(np.mean(all_stds)),
        "overall_max_std": float(np.max(all_stds)),
        "overall_mean_pairwise_distance": float(np.mean(all_pairwise)),
        "overall_max_pairwise_distance": float(np.max(all_pairwise)),
    }

    # Save results
    results_path = os.path.join(output_dir, "consistency_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {results_path}")

    # Save trajectories (executed actions)
    trajectories_path = os.path.join(output_dir, "trajectories.npz")
    np.savez(trajectories_path, trajectories=all_trajectories)
    print(f"  Trajectories saved to {trajectories_path}")

    # Save predictions (full policy predictions)
    # Note: predictions may have variable shapes if action_horizon varies
    # We'll save them as a list of arrays
    predictions_path = os.path.join(output_dir, "predictions.npz")
    np.savez(predictions_path, predictions=all_predictions, allow_pickle=True)
    print(f"  Predictions saved to {predictions_path}")

    # Print summary
    print("\n=== Summary ===")
    print(f"Average std deviation: {results['overall_mean_std']:.6f}")
    print(f"Maximum std deviation: {results['overall_max_std']:.6f}")
    print(f"Average pairwise distance: {results['overall_mean_pairwise_distance']:.6f}")
    print(f"Maximum pairwise distance: {results['overall_max_pairwise_distance']:.6f}")

    return results


@click.group()
def cli():
    """Policy consistency testing tool."""
    pass


@cli.command()
@click.option("--policy-class", type=str, required=True, help="Policy class (module:ClassName)")
@click.option("--policy-config", type=str, required=True, help="Policy config as YAML string")
@click.option("--env-class", type=str, required=True, help="Environment class (module:ClassName)")
@click.option("--env-config", type=str, default="{}", help="Environment config as YAML string (include 'episode_id' here for replay envs)")
@click.option("--device", type=str, default="cuda", help="Device (cpu/cuda)")
@click.option("--output-path", type=str, required=True, help="Output zarr file path")
@click.option("--desired-control-frequency", type=float, default=30.0, help="Control frequency (Hz)")
@click.option("--time-limit", type=float, default=15.0, help="Episode time limit (seconds)")
@click.option("--render/--no-render", default=False, help="Render during recording")
def record(
    policy_class: str,
    policy_config: str,
    env_class: str,
    env_config: str,
    device: str,
    output_path: str,
    desired_control_frequency: float,
    time_limit: float,
    render: bool,
):
    """Record an initial episode for consistency testing."""
    print("=== Recording Initial Episode ===")

    rollout_runner(
        desired_control_frequency=desired_control_frequency,
        render_frequency=desired_control_frequency if render else 0.0,
        policy_class=policy_class,
        policy_config=policy_config,
        env_class=env_class,
        env_config=env_config,
        device=device,
        render=render,
        record=True,
        output_path=output_path,
        obs_to_record=None,
        real_time=False,
        record_video=False,
        time_limit_s=time_limit,
        run_benchmark=False,
        benchmark_results_path=None,
        save_initial_state=True,
        num_episodes=1,
    )


@cli.command()
@click.option("--zarr-path", type=str, required=True, help="Path to recorded episode")
@click.option("--capture-step", type=int, required=True, help="Step to capture and rollout from")
@click.option("--policy-class", type=str, required=True, help="Policy class (module:ClassName)")
@click.option("--policy-config", type=str, required=True, help="Policy config as YAML string")
@click.option("--env-class", type=str, required=True, help="Environment class (module:ClassName)")
@click.option("--env-config", type=str, default="{}", help="Environment config as YAML string")
@click.option("--device", type=str, default="cuda", help="Device (cpu/cuda)")
@click.option("--num-rollouts", type=int, default=10, help="Number of rollout repetitions")
@click.option("--rollout-steps", type=int, default=30, help="Steps per rollout")
@click.option("--output-dir", type=str, required=True, help="Output directory for results")
@click.option("--desired-control-frequency", type=float, default=30.0, help="Control frequency (Hz)")
@click.option("--save-videos/--no-videos", default=True, help="Save rollout videos")
def test(
    zarr_path: str,
    capture_step: int,
    policy_class: str,
    policy_config: str,
    env_class: str,
    env_config: str,
    device: str,
    num_rollouts: int,
    rollout_steps: int,
    output_dir: str,
    desired_control_frequency: float,
    save_videos: bool,
):
    """Test policy consistency from a captured step."""
    policy_cfg = yaml.safe_load(policy_config)
    env_cfg = yaml.safe_load(env_config)

    test_consistency_from_step(
        zarr_path=zarr_path,
        capture_step=capture_step,
        policy_class=policy_class,
        policy_config=policy_cfg,
        env_class=env_class,
        env_config=env_cfg,
        device=device,
        num_rollouts=num_rollouts,
        rollout_steps=rollout_steps,
        output_dir=output_dir,
        desired_control_frequency=desired_control_frequency,
        save_videos=save_videos,
    )


if __name__ == "__main__":
    cli()
