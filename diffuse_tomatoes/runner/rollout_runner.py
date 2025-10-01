"""This script runs a policy in a specified environment, allowing for real-time control and rendering."""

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

from diffuse_tomatoes.policies.base_policy import BasePolicy

register_codecs()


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
    """
    policy_module, policy_class = policy_class.rsplit(":", 1)
    policy_config = yaml.safe_load(policy_config)
    policy: BasePolicy = getattr(import_module(policy_module), policy_class)(**policy_config)
    policy.to(device)

    env_module, env_class = env_class.rsplit(":", 1)
    env_config = yaml.safe_load(env_config)
    base_env: gym.Env = getattr(import_module(env_module), env_class)(render_mode="rgb_array", **env_config)

    obs_to_record = obs_to_record.split(",") if obs_to_record else None

    sim_timestep = base_env.sim_timestep
    sim_substeps = max(1, int(round((1.0 / desired_control_frequency) / sim_timestep)))
    actual_control_dt = sim_substeps * sim_timestep
    actual_control_frequency = 1.0 / actual_control_dt

    env = base_env
    if record_video:
        env = RecordVideo(env, video_folder=".")
    if time_limit_s is not None:
        max_episode_steps = int(time_limit_s * actual_control_frequency)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        print(f"Episode steps limit: {max_episode_steps}")

    print(f"Simulation frequency: {1.0 / sim_timestep:.2f} Hz")
    print(f"Desired control frequency: {desired_control_frequency:.2f} Hz")
    print(f"Actual control frequency: {actual_control_frequency:.2f} Hz")
    print(f"Simulation substeps: {sim_substeps}")

    base_env.set_nstep(sim_substeps)

    if record:
        assert output_path, "Output path must be specified for recording."
        print(f"Recording rollouts to {output_path}")
        replay_buffer = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())

    if render:
        base_env.render(debug=True)
    obs, _ = env.reset()
    compressors = {key: JpegXl(level=99, numthreads=1) if value.ndim == 4 else "disk" for key, value in obs.items()}

    next_control_step = time.time()
    next_render_sync = next_control_step
    episode = list()
    try:
        while True:
            control_loop_start = time.time()
            actions = policy(obs)
            next_obs, reward, terminated, truncated, info = env.step(actions)

            if render:
                if control_loop_start >= next_render_sync:
                    base_env.render(debug=True)
                    while next_render_sync < control_loop_start:
                        next_render_sync += 1.0 / render_frequency

            next_control_step += actual_control_dt
            if real_time:
                sleep_time = next_control_step - time.time()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    print(f"Control loop took too long: {abs(sleep_time):.4f} seconds")

            if terminated or truncated:

                if record:
                    data_dict = dict()
                    if episode:
                        for key in episode[0].keys():
                            data_dict[key] = np.stack([x[key] for x in episode])
                        replay_buffer.add_episode(data_dict, compressors=compressors)

                episode = list()

                next_control_step = time.time()
                next_render_sync = next_control_step

                obs, info = env.reset()
                policy.reset()

                if "exit" in info:
                    print("Environment requested exit, ending the run now.")
                    break

                continue

            episode.append(
                {
                    "action": actions,
                    "action.robot0_joints_pos": actions,
                }
            )
            for key in obs:
                if obs_to_record is None or key in obs_to_record:
                    episode[-1][key] = obs[key].copy()

            obs = next_obs
    except KeyboardInterrupt:
        print("Shutting down.")
    finally:
        if record:
            print("Saving recorded rollouts...")
            os.makedirs(Path(output_path).parent, exist_ok=True)
            with zarr.ZipStore(output_path, mode="w") as zip_store:
                replay_buffer.save_to_store(store=zip_store, compressors=compressors)
        env.close()
