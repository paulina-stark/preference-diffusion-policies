"""This script runs a policy in a specified environment, allowing for real-time control and rendering."""

import json
import os
import time
from importlib import import_module
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
import zarr
from diffusion_policy.codecs.imagecodecs_numcodecs import JpegXl, register_codecs
from diffusion_policy.common.replay_buffer import ReplayBuffer
from gymnasium.wrappers import TimeLimit
from gymnasium.wrappers.rendering import RecordVideo

from diffuse_tomatoes.common.env_state import EnvState
from diffuse_tomatoes.policies.base_policy import BasePolicy
from diffuse_tomatoes.runner import event_tracker

register_codecs()


def _is_image_array(arr: np.ndarray) -> bool:
    # Treat uint8 HxW or HxWxC (C=1/3/4) and stacked TxHxWxC as images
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
    # Choose codecs based on the stacked arrays (after np.stack)
    threads = max(1, (os.cpu_count() or 2) // 2)
    comp = {}
    for k, v in data_dict.items():
        comp[k] = "disk"
    return comp


def rollout_runner(
    desired_control_frequency: float,
    render_frequency: float,
    policy_class: str,
    policy_config: str,
    env_class: str,
    env_config: str,
    device: str,
    render: bool,
    record: bool,
    output_path: str,
    obs_to_record: str | None = None,
    real_time: bool = True,
    record_video: bool = False,
    time_limit_s: float | None = 15.0,
    run_benchmark: bool = False,
    benchmark_results_path: str | None = None,
    split_by_success: bool = False,
    split_output_dir: str | None = None,
    save_initial_state: bool = False,
    num_episodes: int | None = None,
):
    """Runs a policy in a specified environment, allowing for real-time control and rendering.

    Args:
        desired_control_frequency: The desired control frequency in Hz.
        render_frequency: The frequency at which to render the environment in Hz.
        policy_class: The fully qualified class name of the policy to use, in the format 'module:ClassName'.
        policy_config: A YAML string containing configuration parameters for the policy.
        env_class: The fully qualified class name of the environment to use, in the format 'module:ClassName'.
        env_config: A YAML string containing configuration parameters for the environment.
        device: The device to run the policy on (e.g., 'cpu' or 'cuda').
        render: Whether to enable rendering of the environment.
        record: Whether to record the rollout.
        output_path: The path to save the recorded rollout data, if recording is enabled.
        obs_to_record: None): A comma-separated list of observation keys to record. If None, all observations are recorded.
        real_time: If True, the control loop will run in real-time. If False, it will run as fast as possible.
        record_video: If True, record video.
        time_limit_s: If not None, limit the time (in seconds) an episode runs until reset to the specified value.
        run_benchmark: If True, run benchmark episodes instead of continuous rollouts.
        benchmark_results_path: If running benchmark, path to save results.
        split_by_success: If True, split recorded episodes into successful and failed datasets.
        split_output_dir: Directory to save split datasets (creates successful.zarr.zip and failed.zarr.zip).
        save_initial_state: If True, save the initial environment state to a 'consistency_meta' group for policy consistency testing.
        num_episodes: If not None, exit after completing this many episodes. If None, run continuously until interrupted.
    """
    policy_module, policy_class = policy_class.rsplit(":", 1)
    policy_config = yaml.safe_load(policy_config)
    policy: BasePolicy = getattr(import_module(policy_module), policy_class)(**policy_config)
    policy.to(device)

    env_module, env_class = env_class.rsplit(":", 1)
    env_config = yaml.safe_load(env_config)
    base_env: gym.Env = getattr(import_module(env_module), env_class)(render_mode="rgb_array", **env_config)

    obs_to_record_list = obs_to_record.split(",") if obs_to_record else None

    sim_timestep = base_env.sim_timestep
    sim_substeps = max(1, int(round((1.0 / desired_control_frequency) / sim_timestep)))
    actual_control_dt = sim_substeps * sim_timestep
    actual_control_frequency = 1.0 / actual_control_dt

    render_stride = None
    if render and render_frequency > 0:
        render_stride = max(1, int(round(actual_control_frequency / render_frequency)))

    env = base_env
    if record_video:
        video_dir = benchmark_results_path if benchmark_results_path else "."
        env = RecordVideo(env, video_folder=video_dir, episode_trigger=lambda x: True)
    if time_limit_s is not None:
        max_episode_steps = int(time_limit_s * actual_control_frequency)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        print(f"Episode steps limit: {max_episode_steps}")

    print(f"Simulation frequency: {1.0 / sim_timestep:.2f} Hz")
    print(f"Desired control frequency: {desired_control_frequency:.2f} Hz")
    print(f"Actual control frequency: {actual_control_frequency:.2f} Hz")
    print(f"Simulation substeps: {sim_substeps}")
    if render_stride is not None:
        print(f"Render stride: every {render_stride} control steps")

    base_env.set_nstep(sim_substeps)

    if split_by_success:
        assert split_output_dir, "split_output_dir must be specified when split_by_success is True."
        record = True  # Enable recording when splitting
        print(f"Recording rollouts with success splitting to {split_output_dir}")
        successful_buffer = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())
        failed_buffer = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())
    elif record:
        assert output_path, "Output path must be specified for recording."
        print(f"Recording rollouts to {output_path}")
        replay_buffer = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())

    if render:
        base_env.render(debug=True)
    obs, _ = env.reset()

    # Enable event tracking if either benchmarking or splitting by success
    track_events = run_benchmark or split_by_success
    tracker = event_tracker.BenchmarkTracker(env, run_benchmark=track_events)
    # Capture initial state if requested (for policy consistency testing)
    initial_state = None
    if save_initial_state:
        initial_state = EnvState.from_env(base_env, include_visual=True)

    selected_keys = [k for k in obs.keys() if (obs_to_record_list is None or k in obs_to_record_list)]
    episode = {k: [] for k in selected_keys}
    episode["action"] = []
    episode["action.robot0_joints_pos"] = []

    # Track gripper state and capture points for consistency testing
    gripper_close_step = None
    gripper_threshold = 0.03
    capture_states = {}  # step -> EnvState mapping
    capture_interval = 5  # Save every 5th step
    capture_lookback = 100  # Save 100 steps before gripper close

    step_idx = 0
    episode_count = 0
    t0 = time.perf_counter()
    last_warn = t0

    try:
        while True:
            target_time = t0 + step_idx * actual_control_dt

            actions = policy(obs)
            next_obs, reward, terminated, truncated, info = env.step(actions)

            if render and render_stride is not None and (step_idx % render_stride == 0):
                base_env.render(debug=True)

            if real_time:
                now = time.perf_counter()
                sleep_time = target_time - now
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    if (now - last_warn) > 2.0:
                        print(f"Control loop took too long: {abs(sleep_time):.4f} seconds")
                        last_warn = now

            tracker.update()

            # Detect gripper close and save capture states (for consistency testing)
            if save_initial_state and gripper_close_step is None:
                gripper_pos = actions[-1]  # Last joint is gripper
                if gripper_pos < gripper_threshold:
                    gripper_close_step = step_idx
                    print(f"  Gripper closed detected at step {gripper_close_step}")

                # Save env state every 5 steps (we'll filter later to keep only relevant ones)
                if step_idx % capture_interval == 0:
                    capture_states[step_idx] = EnvState.from_env(base_env, include_visual=True)

            if terminated or truncated:
                # Check success BEFORE finalizing (which resets the state)
                is_successful = (
                    tracker._state["peduncle_in_crate"] and not tracker._state["contact_other_peduncle"]
                )
                print("tracker state:", tracker._state)

                # Finalize benchmark after checking state
                tracker.finalize_benchmark()

                if record and episode["action"]:
                    data_dict = {k: np.stack(v, axis=0) for k, v in episode.items()}
                    compressors = _build_compressors_from_episode(data_dict)

                    if split_by_success:
                        # Use the success flag captured before finalize
                        if is_successful:
                            successful_buffer.add_episode(data_dict, compressors=compressors)
                            print("Episode saved to successful buffer.")
                        else:
                            failed_buffer.add_episode(data_dict, compressors=compressors)
                            print("Episode saved to failed buffer.")
                    else:
                        # Always add episode to replay buffer, regardless of success
                        replay_buffer.add_episode(data_dict, compressors=compressors)

                episode_count += 1

                # Exit if we've completed the requested number of episodes
                if num_episodes is not None and episode_count >= num_episodes:
                    print(f"Completed {episode_count} episode(s) after {step_idx} steps. Exiting.")
                    break

                episode = {k: [] for k in selected_keys}
                episode["action"] = []
                episode["action.robot0_joints_pos"] = []

                obs, info = env.reset()
                policy.reset()

                if "exit" in info:
                    print("Environment requested exit, ending the run now.")
                    break

                step_idx = 0
                t0 = time.perf_counter()
                last_warn = t0
                continue

            episode["action"].append(np.array(actions, dtype=np.float32))
            episode["action.robot0_joints_pos"].append(np.array(actions, dtype=np.float32))
            for k in selected_keys:
                v = obs[k]
                # Copy only images (uint8); numeric states can be viewed (but copy is safest if env reuses buffers)
                if isinstance(v, np.ndarray) and v.dtype == np.uint8:
                    episode[k].append(v.copy())
                else:
                    episode[k].append(np.array(v, copy=True))

            obs = next_obs
            step_idx += 1

    except KeyboardInterrupt:
        print("Shutting down.")
        # Save any remaining episode data on keyboard interrupt
        if record and episode["action"]:
            data_dict = {k: np.stack(v, axis=0) for k, v in episode.items()}
            compressors = _build_compressors_from_episode(data_dict)
            replay_buffer.add_episode(data_dict, compressors=compressors)
    finally:
        if run_benchmark and benchmark_results_path is not None:
            os.makedirs(benchmark_results_path, exist_ok=True)
            results_file = os.path.join(benchmark_results_path, "results.json")
            with open(results_file, "w") as f:
                json.dump(tracker.get_results(), f, indent=2)
            print(f"Benchmark results saved to {benchmark_results_path}")
        if split_by_success:
            print("Saving split datasets...")
            os.makedirs(split_output_dir, exist_ok=True)

            successful_path = os.path.join(split_output_dir, "successful.zarr.zip")
            failed_path = os.path.join(split_output_dir, "failed.zarr.zip")

            if successful_buffer.n_episodes > 0:
                with zarr.ZipStore(successful_path, mode="w") as zip_store:
                    successful_buffer.save_to_store(store=zip_store)
                print(f"Saved {successful_buffer.n_episodes} successful episodes to {successful_path}")
            else:
                print("No successful episodes to save.")

            if failed_buffer.n_episodes > 0:
                with zarr.ZipStore(failed_path, mode="w") as zip_store:
                    failed_buffer.save_to_store(store=zip_store)
                print(f"Saved {failed_buffer.n_episodes} failed episodes to {failed_path}")
            else:
                print("No failed episodes to save.")
        elif record:
            print("Saving recorded rollouts...")
            os.makedirs(Path(output_path).parent, exist_ok=True)
            with zarr.ZipStore(output_path, mode="w") as zip_store:
                replay_buffer.save_to_store(store=zip_store)

                # Save consistency testing metadata if requested
                if save_initial_state and initial_state is not None:
                    root = zarr.open(zip_store, mode="a")
                    if "consistency_meta" in root:
                        del root["consistency_meta"]
                    meta_group = root.create_group("consistency_meta")

                    # Save initial state
                    state_dict = initial_state.to_dict()
                    for key, value in state_dict.items():
                        meta_group.create_dataset(f"initial_state/{key}", data=value)

                    # Save gripper close step
                    if gripper_close_step is not None:
                        meta_group.attrs["gripper_close_step"] = int(gripper_close_step)
                        print(f"  Gripper close step: {gripper_close_step}")

                        # Filter and save capture states (100 steps before to gripper close, every 5 steps)
                        min_step = max(0, gripper_close_step - capture_lookback)
                        max_step = gripper_close_step

                        capture_group = meta_group.create_group("capture_states")
                        saved_count = 0
                        for step, state in capture_states.items():
                            if min_step <= step <= max_step:
                                step_group = capture_group.create_group(f"step_{step}")
                                step_state_dict = state.to_dict()
                                for key, value in step_state_dict.items():
                                    step_group.create_dataset(key, data=value)
                                saved_count += 1

                        print(f"  Saved {saved_count} capture states (steps {min_step}-{max_step}, interval={capture_interval})")
                    else:
                        print(f"  Warning: Gripper never closed, no capture states saved")

                    # Save success flag from benchmark
                    if run_benchmark:
                        results = tracker.get_results()
                        if results and len(results) > 0:
                            is_successful = results[0].get("peduncle_in_crate", False)
                            meta_group.attrs["success"] = bool(is_successful)
                            print(f"  Episode success: {is_successful}")

                    print(f"  Initial state saved (qpos: {initial_state.qpos.shape}, qvel: {initial_state.qvel.shape})")
                    print(f"  Attachment states saved for {len(initial_state.attachments)} branches")
        print("Closing environment...")
        try:
            env.close()
            print("Environment closed successfully.")
        except Exception as e:
            print(f"Warning: Error closing environment: {e}")
