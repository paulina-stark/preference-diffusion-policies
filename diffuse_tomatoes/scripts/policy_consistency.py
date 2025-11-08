"""Test policy consistency by rolling out multiple times from the same starting point.

This script has two modes:

1. Record mode: Records a full episode with all observations needed for policy replay
2. Test mode: Replays from a specific step multiple times to test consistency
"""

import json
import os
import time
from importlib import import_module
from pathlib import Path

import click
import gymnasium as gym
import mujoco
import numpy as np
import torch
import yaml
import zarr
from diffusion_policy.codecs.imagecodecs_numcodecs import JpegXl, register_codecs
from diffusion_policy.common.replay_buffer import ReplayBuffer
from gymnasium.wrappers import TimeLimit
from gymnasium.wrappers.rendering import RecordVideo

from diffuse_tomatoes.common.env_state import EnvState
from diffuse_tomatoes.policies.base_policy import BasePolicy

register_codecs()


def _is_image_array(arr: np.ndarray) -> bool:
    """Check if array is an image."""
    if not isinstance(arr, np.ndarray):
        return False
    if arr.dtype != np.uint8:
        return False
    if arr.ndim == 2:
        return True
    if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
        return True
    if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
        return True
    return False


def _build_compressors_from_episode(data_dict: dict) -> dict:
    """Build compressors for zarr storage based on data types."""
    threads = max(1, (os.cpu_count() or 2) // 2)
    comp = {}
    for k, v in data_dict.items():
        comp[k] = JpegXl(level=99, numthreads=threads) if _is_image_array(v) else "disk"
    return comp


def record_episode(
    policy_class: str,
    policy_config: dict,
    env_class: str,
    env_config: dict,
    device: str,
    output_path: str,
    control_frequency: float = 30.0,
    time_limit_s: float = 15.0,
    episode_id: int | None = None,
    render: bool = False,
):
    """Record a full episode with all observations for later replay.

    Args:
        policy_class: Fully qualified policy class name
        policy_config: Policy configuration dict
        env_class: Fully qualified environment class name
        env_config: Environment configuration dict
        device: Device to run policy on
        output_path: Path to save recorded episode
        control_frequency: Control frequency in Hz
        time_limit_s: Episode time limit in seconds
        episode_id: Episode ID to record (for replay envs, resets to this episode)
        render: Whether to render during recording
    """
    print("=== Recording Initial Episode ===")

    # Load policy
    policy_module, policy_cls = policy_class.rsplit(":", 1)
    policy: BasePolicy = getattr(import_module(policy_module), policy_cls)(**policy_config)
    policy.to(device)

    # Load environment
    env_module, env_cls = env_class.rsplit(":", 1)
    base_env: gym.Env = getattr(import_module(env_module), env_cls)(render_mode="rgb_array", **env_config)

    # Calculate control parameters
    sim_timestep = base_env.sim_timestep
    sim_substeps = max(1, int(round((1.0 / control_frequency) / sim_timestep)))
    actual_control_dt = sim_substeps * sim_timestep
    actual_control_frequency = 1.0 / actual_control_dt

    print(f"Control frequency: {actual_control_frequency:.2f} Hz")

    # Set up environment
    env = base_env
    if time_limit_s is not None:
        max_episode_steps = int(time_limit_s * actual_control_frequency)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        print(f"Episode steps limit: {max_episode_steps}")

    base_env.set_nstep(sim_substeps)

    # Set episode ID if specified (for replay environments)
    if episode_id is not None:
        print(f"Setting episode ID to {episode_id}")
        base_env._episode_id = episode_id - 1  # -1 because reset() increments it

    # Reset and run episode
    obs, _ = env.reset()

    # Verify the episode ID was set correctly
    if episode_id is not None:
        actual_episode_id = base_env._episode_id
        print(f"After reset, episode ID is: {actual_episode_id} (expected: {episode_id})")
        if actual_episode_id != episode_id:
            print(f"WARNING: Episode ID mismatch! Expected {episode_id}, got {actual_episode_id}")

    # Capture the complete initial environment state for consistency testing
    initial_state = EnvState.from_env(base_env, include_visual=True)

    # Record all observations and actions
    episode_data = {k: [] for k in obs.keys()}
    episode_data["action"] = []
    episode_data["action.robot0_joints_pos"] = []

    step_idx = 0
    terminated = False
    truncated = False

    print("Running episode...")
    while not (terminated or truncated):
        if render:
            base_env.render(debug=True)

        action = policy(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # Record action
        episode_data["action"].append(np.array(action, dtype=np.float32))
        episode_data["action.robot0_joints_pos"].append(np.array(action, dtype=np.float32))

        # Record observations
        for k in obs.keys():
            v = obs[k]
            if isinstance(v, np.ndarray) and v.dtype == np.uint8:
                episode_data[k].append(v.copy())
            else:
                episode_data[k].append(np.array(v, copy=True))

        obs = next_obs
        step_idx += 1

    print(f"Episode finished after {step_idx} steps")

    # Save to zarr
    print(f"Saving episode to {output_path}...")
    data_dict = {k: np.stack(v, axis=0) for k, v in episode_data.items()}
    compressors = _build_compressors_from_episode(data_dict)

    replay_buffer = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())
    replay_buffer.add_episode(data_dict, compressors=compressors)

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with zarr.ZipStore(output_path, mode="w") as zip_store:
        replay_buffer.save_to_store(store=zip_store, compressors=compressors)

        # Save initial state in a separate group for consistency testing
        root = zarr.open(zip_store, mode="a")
        if "consistency_meta" in root:
            del root["consistency_meta"]
        meta_group = root.create_group("consistency_meta")

        # Save all state data using EnvState
        state_dict = initial_state.to_dict()
        for key, value in state_dict.items():
            meta_group.create_dataset(key, data=value)

    env.close()
    print(f"  Episode saved to {output_path}")
    print(f"  Total steps: {step_idx}")
    print(f"  Initial state saved (qpos: {initial_state.qpos.shape}, qvel: {initial_state.qvel.shape})")
    print(f"  Attachment states saved for {len(initial_state.attachments)} branches")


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
    control_frequency: float = 30.0,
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
        control_frequency: Control frequency in Hz
        save_videos: Whether to save videos of rollouts
    """
    print("\n=== Testing Policy Consistency ===")
    print(f"Loading episode from {zarr_path}")

    # Load recorded episode
    with zarr.ZipStore(zarr_path, mode="r") as zip_store:
        root = zarr.open(zip_store, mode="r")
        data_group = root["data"]  # ReplayBuffer stores data under 'data' group
        episode_data = {}
        for key in data_group.keys():
            episode_data[key] = data_group[key][:]  # Load all timesteps

        # Load initial state from consistency_meta group
        meta_group = root["consistency_meta"]
        state_dict = {key: meta_group[key][:] for key in meta_group.keys()}
        initial_state = EnvState.from_dict(state_dict)

    attachment_summary = {k: v["attached"] for k, v in initial_state.attachments.items()}
    print(f"Loaded initial MuJoCo state (qpos shape: {initial_state.qpos.shape}, qvel shape: {initial_state.qvel.shape})")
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
    sim_substeps = max(1, int(round((1.0 / control_frequency) / sim_timestep)))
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
@click.option("--env-config", type=str, default="{}", help="Environment config as YAML string")
@click.option("--device", type=str, default="cuda", help="Device (cpu/cuda)")
@click.option("--output", type=str, required=True, help="Output zarr file path")
@click.option("--control-frequency", type=float, default=30.0, help="Control frequency (Hz)")
@click.option("--time-limit", type=float, default=15.0, help="Episode time limit (seconds)")
@click.option("--episode-id", type=int, default=None, help="Episode ID to record (for replay envs)")
@click.option("--render/--no-render", default=False, help="Render during recording")
def record(
    policy_class: str,
    policy_config: str,
    env_class: str,
    env_config: str,
    device: str,
    output: str,
    control_frequency: float,
    time_limit: float,
    episode_id: int,
    render: bool,
):
    """Record an initial episode for consistency testing."""
    policy_cfg = yaml.safe_load(policy_config)
    env_cfg = yaml.safe_load(env_config)

    record_episode(
        policy_class=policy_class,
        policy_config=policy_cfg,
        env_class=env_class,
        env_config=env_cfg,
        device=device,
        output_path=output,
        control_frequency=control_frequency,
        time_limit_s=time_limit,
        episode_id=episode_id,
        render=render,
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
@click.option("--control-frequency", type=float, default=30.0, help="Control frequency (Hz)")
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
    control_frequency: float,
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
        control_frequency=control_frequency,
        save_videos=save_videos,
    )


if __name__ == "__main__":
    cli()
