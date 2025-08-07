"""A module to inject recorded movement data to MuJoCo."""

import numcodecs
import numpy as np
from imagecodecs.numcodecs import Jpegxl

from diffuse_tomatoes.envs.Z1TeleopEnv import Z1TeleopEnv

from .replay_buffer import ReplayBuffer

numcodecs.register_codec(Jpegxl)


def load_timestamp_and_trajectory_from_zarr_datastore(
    zarr_file_path: str,
    trajectory_action_path: str = "action.robot0_joints_pos",
    trajectory_state_path: str = "state.robot0_joints_pos",
    trajectory_timestamp_path: str = "state.timestamp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load timestamp and trajectory from zarr datastore.

    Args:
        zarr_file_path: The zarr datastore file path.
        trajectory_action_path: The pathon within the zarr datastore to the trajectory action data.
        trajectory_state_path: The pathon within the zarr datastore to the trajectory state data.
        trajectory_timestamp_path: The pathon within the zarr datastore to the timestamp data.

    Returns:
        A tuple of numpy arrays containing the action, state and timestamp data.
    """
    data_zarr = ReplayBuffer.create_from_path(zarr_file_path)
    trajectory_action = np.asarray(data_zarr.data[trajectory_action_path][:])
    trajectory_state = np.asarray(data_zarr.data[trajectory_state_path][:])
    trajectory_timestamp = np.asarray(data_zarr.data[trajectory_timestamp_path][:])
    return trajectory_action, trajectory_state, trajectory_timestamp


def run_from_zarr_data(action_data: np.ndarray, timestamps: np.ndarray, normalize_timestamps: bool = True):
    """Run the simulated movement from a real recording.

    Args:
        action_data: The robot arm action data.
        timestamps: The corresponding timestamps where these action data points were recorded.
        normalize_timestamps: Whether to subtract the value of the first timestam from all timestamps.
    """
    if normalize_timestamps:
        timestamps = timestamps - timestamps[0]

    def find_nearest(array: np.ndarray, value: float) -> int:
        index = int(np.searchsorted(array, value, side="left"))
        if index > 0 and (index == len(array) or abs(value - array[index - 1]) < abs(value - array[index])):
            index -= 1
        return index

    def get_current_action(action_data: np.ndarray, timestamps: np.ndarray, current_timestamp: float) -> np.ndarray:
        index = find_nearest(timestamps, current_timestamp)
        return action_data[index]

    env = Z1TeleopEnv()

    try:
        obs, _ = env.reset()
        while True:
            current_timestamp = env.get_current_time()
            joint_angles = get_current_action(action_data, timestamps, current_timestamp)
            action = np.clip(joint_angles, env.action_space.low, env.action_space.high)

            obs, _, terminated, truncated, _ = env.step(action)
            env.render()

            if terminated or truncated:
                obs, _ = env.reset(options={"initial_qpos": np.array(joint_angles)})
    except KeyboardInterrupt:
        print("Shutting down.")
    finally:
        env.close()


if __name__ == "__main__":
    zarr_path = "/data/datasets/umi/2025.07.25_lab_recording_varying_depth/umi_dataset/train/umi_dataset.zarr.zip"
    trajectory_action, _, trajectory_timestamp = load_timestamp_and_trajectory_from_zarr_datastore(zarr_path)
    run_from_zarr_data(trajectory_action, trajectory_timestamp)
