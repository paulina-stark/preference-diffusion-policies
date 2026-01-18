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
from diffuse_tomatoes.common.action_noise import (
    RangeScaledNoiseGenerator,
    AnnealedNoiseGenerator,
)
from diffuse_tomatoes.policies.base_policy import BasePolicy
from diffuse_tomatoes.runner.rollout_runner import rollout_runner
from diffuse_tomatoes.runner import event_tracker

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
    action_noise_scale: float = 0.0,
    noise_type: str = "white",
    use_range_scaling: bool = False,
    range_scale_file: str = None,
    range_scale_percent: float = 0.1,
    anneal_noise: bool = True,
    noise_steps: int = None,
    stop_after_success: int = None,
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
        action_noise_scale: Standard deviation of Gaussian noise to add to actions (0.0 = no noise)
        noise_type: Type of noise - "white", "ou" (Ornstein-Uhlenbeck), or "pink"
        use_range_scaling: Whether to scale noise by per-joint action ranges from data
        range_scale_file: Path to .npy file with per-joint range scales (for range scaling)
        range_scale_percent: Fraction of range to use as noise scale (default: 0.1 = 10%)
        anneal_noise: Whether to linearly anneal noise from initial scale to 0
        noise_steps: Number of initial steps to apply noise (None = all steps). If set, noise only applied for first N steps
        stop_after_success: If set, stop the rollout N steps after peduncle_in_crate is detected. None = run full rollout_steps.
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

        # Load consistency metadata
        meta_group = root["consistency_meta"]

        # Check if we have new metadata format with capture states
        has_capture_states = "capture_states" in meta_group

        if has_capture_states:
            # New format: read metadata directly
            gripper_close_step = meta_group.attrs.get("gripper_close_step", None)
            episode_success = meta_group.attrs.get("success", None)

            print(f"Episode metadata:")
            if gripper_close_step is not None:
                print(f"  Gripper close step: {gripper_close_step}")
            if episode_success is not None:
                print(f"  Original episode success: {episode_success}")

            # Check if requested capture_step has a saved state
            # If not, find the closest saved state
            available_steps = sorted([int(k.split('_')[1]) for k in meta_group["capture_states"].keys()])

            if capture_step not in available_steps:
                # Find closest saved step
                closest_step = min(available_steps, key=lambda x: abs(x - capture_step))
                print(f"  Warning: Requested capture step {capture_step} not in saved states")
                print(f"  Using closest saved step: {closest_step} (available: {available_steps})")
                capture_step = closest_step

            capture_state_key = f"capture_states/step_{capture_step}"

            # Load capture state directly
            capture_state_group = meta_group[capture_state_key]
            state_dict = {key: capture_state_group[key][:] for key in capture_state_group.keys()}
            capture_state = EnvState.from_dict(state_dict)

            print(f"Loaded capture state directly from step {capture_step}")
            attachment_summary = {k: v["attached"] for k, v in capture_state.attachments.items()}
            print(f"  Attachment states: {attachment_summary}")

            # We don't need to replay, capture_state is ready to use
            need_replay = False
        else:
            # Old format: load initial state, will need to replay
            state_dict = {key: meta_group[key][:] for key in meta_group.keys() if not key.startswith('initial_state/')}
            initial_state = EnvState.from_dict(state_dict)

            attachment_summary = {k: v["attached"] for k, v in initial_state.attachments.items()}
            print(
                f"Loaded initial MuJoCo state (qpos shape: {initial_state.qpos.shape}, qvel shape: {initial_state.qvel.shape})"
            )
            print(f"Loaded attachment states for {len(initial_state.attachments)} branches: {attachment_summary}")

            need_replay = True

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

    # Prepare the capture state
    if need_replay:
        # Old format: replay to capture_step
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
    else:
        # New format: capture_state already loaded, just restore it once to warm up policy
        print(f"\nUsing pre-saved capture state from step {capture_step}")
        capture_state.restore_to_env(base_env)
        obs = base_env._get_obs()
        _ = base_env.render()
        policy.reset()

        # Warm up policy by replaying to this point
        print(f"  Warming up policy by replaying {capture_step} steps...")
        for step in range(capture_step):
            _ = policy(obs)
            action = episode_data["action"][step]
            obs, _, _, _, _ = env.step(action)

        print(f"  Policy warmed up to step {capture_step}")

    # Store all rollout trajectories (executed actions)
    all_trajectories = []
    # Store all rollout predictions (full policy predictions)
    all_predictions = []
    # Store benchmark trackers for each rollout
    all_benchmark_trackers = []
    # Store all rollout observations for complete episode reconstruction
    all_rollout_observations = []

    # Initialize noise generator if needed
    noise_generator = None
    action_dim = env.action_space.shape[0]

    # Determine which scaling method to use
    if action_noise_scale > 0.0 or use_range_scaling:
        colored_noise_params = {
            "theta": 0.5,  # Mean reversion rate for OU process (higher = shorter correlation)
            "sigma": 1.0,  # Volatility (scale is controlled by base_scale)
            "dt": 1.0,     # Time step
            "num_octaves": 2,  # For pink noise (further reduced to 2)
        }

        if use_range_scaling:
            # Use data-driven per-joint range scaling
            base_generator = RangeScaledNoiseGenerator(
                action_dim=action_dim,
                range_file=range_scale_file,
                scale_percent=range_scale_percent,
                noise_type=noise_type,
                colored_noise_params=colored_noise_params,
            )
            print(f"Using range-scaled noise: {range_scale_percent*100:.0f}% of per-joint range")
            print(f"  Scaling factors: {base_generator.get_scaling_factors()}")
        else:
            # Use simple colored noise without any scaling
            if noise_type == "ou":
                from diffuse_tomatoes.common.action_noise import ColoredNoiseGenerator
                noise_generator_base = ColoredNoiseGenerator(
                    dim=action_dim,
                    theta=0.5,  # Higher theta = faster mean reversion = shorter correlation
                    sigma=action_noise_scale,
                    dt=1.0,
                )
                # Wrap in a simple class that has a sample method compatible with our interface
                class SimpleNoiseWrapper:
                    def __init__(self, gen, scale):
                        self.gen = gen
                        self.base_scale = scale
                    def reset(self):
                        self.gen.reset()
                    def sample(self, action, **kwargs):
                        return action + self.gen.sample()
                base_generator = SimpleNoiseWrapper(noise_generator_base, action_noise_scale)
            elif noise_type == "pink":
                from diffuse_tomatoes.common.action_noise import PinkNoiseGenerator
                noise_generator_base = PinkNoiseGenerator(
                    dim=action_dim,
                    num_octaves=2,  # Further reduced to 2 for lower intensity
                )
                class SimpleNoiseWrapper:
                    def __init__(self, gen, scale):
                        self.gen = gen
                        self.base_scale = scale
                    def reset(self):
                        self.gen.reset()
                    def sample(self, action, **kwargs):
                        return action + self.gen.sample() * self.base_scale
                base_generator = SimpleNoiseWrapper(noise_generator_base, action_noise_scale)
            else:  # white noise
                # Use simple wrapper for white noise
                class WhiteNoiseWrapper:
                    def __init__(self, scale, dim):
                        self.base_scale = scale
                        self.dim = dim
                    def reset(self):
                        pass
                    def sample(self, action, **kwargs):
                        return action + np.random.randn(self.dim) * self.base_scale
                base_generator = WhiteNoiseWrapper(action_noise_scale, action_dim)

        # Determine effective noise steps
        effective_noise_steps = noise_steps if noise_steps is not None else rollout_steps

        # Wrap with annealing if requested
        if anneal_noise:
            noise_generator = AnnealedNoiseGenerator(
                base_generator=base_generator,
                initial_scale=1.0,  # Start at full scale (base_scale is already in the generator)
                final_scale=0.0,    # End at no noise
                total_steps=effective_noise_steps,
                annealing_type="linear",
            )
        else:
            noise_generator = base_generator

    # Run consistency test rollouts
    for rollout_idx in range(num_rollouts):
        print(f"\nRollout {rollout_idx + 1}/{num_rollouts}")

        # Initialize benchmark tracker for this rollout
        tracker = event_tracker.BenchmarkTracker(env, run_benchmark=True)

        # Reset noise generator for this rollout
        if noise_generator is not None:
            noise_generator.reset()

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

        # Store complete observations for this rollout
        rollout_observations = []

        success_step = None  # Step at which peduncle_in_crate was first detected

        for step in range(rollout_steps):
            action = policy(obs)

            # Add noise to action using the noise generator
            # Only apply noise for the first noise_steps (if specified)
            if noise_generator is not None:
                if noise_steps is None or step < noise_steps:
                    action = noise_generator.sample(action)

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

            # Store complete observation (before checking termination)
            rollout_observations.append({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in obs.items()})

            # Update benchmark tracker
            tracker.update()

            # Track when success first occurs
            if success_step is None and tracker._state.get("peduncle_in_crate", False):
                success_step = step
                print(f"  Peduncle in crate at step {step}")

            # Early stop N steps after success
            if stop_after_success is not None and success_step is not None:
                if step >= success_step + stop_after_success:
                    print(f"  Stopping {stop_after_success} steps after success (step {step})")
                    break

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
                    # Also pad observations with last observation
                    rollout_observations.append({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in obs.items()})
                break

        all_trajectories.append(np.array(trajectory))
        all_predictions.append(predictions)
        all_rollout_observations.append(rollout_observations)
        all_benchmark_trackers.append(tracker)

        # Finalize benchmark to save the state
        tracker.finalize_benchmark()

        # Save benchmark results for this rollout
        trajectories_folder = os.path.join(output_dir, "trajectories")
        os.makedirs(trajectories_folder, exist_ok=True)
        benchmark_path = os.path.join(trajectories_folder, f"rollout_{rollout_idx}_benchmark.json")
        results = tracker.get_results()
        # Since results is a list with one episode, save the first (and only) element
        if results:
            with open(benchmark_path, "w") as f:
                json.dump(results[0], f, indent=2)
            print(f"  Saved benchmark to {benchmark_path}")
        else:
            print(f"  Warning: No benchmark results to save for rollout {rollout_idx}")

        # Save complete rollout observations as zarr file
        rollout_zarr_folder = os.path.join(output_dir, "rollout_episodes")
        os.makedirs(rollout_zarr_folder, exist_ok=True)
        rollout_zarr_path = os.path.join(rollout_zarr_folder, f"rollout_{rollout_idx}.zarr")

        # Create zarr file with complete observations
        if os.path.exists(rollout_zarr_path):
            import shutil
            shutil.rmtree(rollout_zarr_path)

        rollout_store = zarr.storage.ZipStore(rollout_zarr_path, mode='w')
        rollout_root = zarr.open(rollout_store, mode='w')

        # Create data group
        rollout_data_group = rollout_root.create_group('data')

        # Convert list of obs dicts to dict of arrays
        obs_arrays = {}
        if rollout_observations:
            # Get all keys from first observation
            for key in rollout_observations[0].keys():
                # Stack all observations for this key
                obs_arrays[key] = np.array([obs[key] for obs in rollout_observations])

        # Save all observation arrays
        for key, array in obs_arrays.items():
            rollout_data_group.create_dataset(key, data=array)

        # Also save actions
        rollout_data_group.create_dataset('action', data=np.array(trajectory))

        # Create metadata group
        rollout_meta_group = rollout_root.create_group('meta')
        rollout_meta_group.attrs['success'] = not (terminated or truncated) or step == rollout_steps - 1
        rollout_meta_group.attrs['rollout_idx'] = rollout_idx
        rollout_meta_group.attrs['capture_step'] = capture_step
        rollout_meta_group.attrs['rollout_steps'] = len(trajectory)
        rollout_meta_group.create_dataset('episode_ends', data=np.array([len(trajectory)], dtype=np.int64))

        rollout_store.close()
        print(f"  Saved complete rollout episode to {rollout_zarr_path}")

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
@click.option("--run-benchmark/--no-benchmark", default=False, help="Run benchmark tracking")
@click.option("--benchmark-results-path", type=str, default=None, help="Path to save benchmark results")
@click.option("--record-video/--no-record-video", default=False, help="Record video of the episode")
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
    run_benchmark: bool,
    benchmark_results_path: str,
    record_video: bool,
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
        record_video=record_video,
        time_limit_s=time_limit,
        run_benchmark=run_benchmark,
        benchmark_results_path=benchmark_results_path,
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
@click.option("--action-noise-scale", type=float, default=0.0, help="Base scale of noise to add to actions")
@click.option("--noise-type", type=click.Choice(["white", "ou", "pink"]), default="white", help="Type of noise: white, ou (Ornstein-Uhlenbeck), or pink")
@click.option("--use-range-scaling/--no-range-scaling", default=False, help="Scale noise by per-joint action ranges from data")
@click.option("--range-scale-file", type=str, default=None, help="Path to .npy file with per-joint range scales")
@click.option("--range-scale-percent", type=float, default=0.1, help="Fraction of range to use as noise (default: 0.1 = 10%)")
@click.option("--anneal-noise/--no-anneal-noise", default=True, help="Linearly anneal noise to 0")
@click.option("--noise-steps", type=int, default=None, help="Number of initial steps to apply noise (None = all steps)")
@click.option("--stop-after-success", type=int, default=None, help="Stop rollout N steps after peduncle_in_crate detected (None = run full rollout)")
@click.option("--seed", type=int, default=None, help="Random seed for reproducibility (None = use current time)")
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
    action_noise_scale: float,
    noise_type: str,
    use_range_scaling: bool,
    range_scale_file: str,
    range_scale_percent: float,
    anneal_noise: bool,
    noise_steps: int,
    stop_after_success: int,
    seed: int,
):
    """Test policy consistency from a captured step."""
    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)
        import random
        random.seed(seed)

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
        action_noise_scale=action_noise_scale,
        noise_type=noise_type,
        use_range_scaling=use_range_scaling,
        range_scale_file=range_scale_file,
        range_scale_percent=range_scale_percent,
        anneal_noise=anneal_noise,
        noise_steps=noise_steps,
        stop_after_success=stop_after_success,
    )


if __name__ == "__main__":
    cli()
