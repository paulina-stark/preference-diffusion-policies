"""ReplayPolicy class for executing actions based on pre-recorded trajectories from a zarr datastore."""
from pathlib import Path

import numcodecs
import numpy as np
import torch
from diffusion_policy.common.replay_buffer import ReplayBuffer
from imagecodecs.numcodecs import Jpegxl

numcodecs.register_codec(Jpegxl)


class ReplayPolicy(torch.nn.Module):
    """A policy that replays actions from pre-recorded trajectories stored in a zarr datastore."""

    def __init__(self, zarr_file_path: str, normalize_timestamps: bool = True, timestamp_speedup_factor: float = 1.0):
        """Initialize the ReplayPolicy with a path to a zarr file.

        Args:
            zarr_file_path (str): The path to the zarr datastore file containing the recorded trajectories.
            normalize_timestamps (bool): If True, normalizes timestamps to start from zero.
            timestamp_speedup_factor (float): Factor by which to speed up the timestamps.
        """
        super().__init__()
        self._action_data = self._load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
            zarr_file_path=zarr_file_path,
        )
        # self._action_data = self._create_simulated_episode_ids_to_actions_and_timestamps()
        self._action_data = {id: (data[0], data[1] / timestamp_speedup_factor) for id, data in self._action_data.items()}
        if normalize_timestamps:
            self._action_data = {id: (data[0], data[1] - data[1][0]) for id, data in self._action_data.items()}

        self.register_buffer("_device_sentinel", torch.empty(0), persistent=False)

        self._episode_id = 0
        self._data = self._action_data[self._episode_id]

    @property
    def _device(self) -> torch.device:
        # Exposes a torch.device you can pass as device=self._device
        return self._device_sentinel.device

    def _load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
        self,
        zarr_file_path: str,
        trajectory_action_path: str = "action.robot0_joints_pos",
        trajectory_timestamp_path: str = "state.timestamp",
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Load timestamp and trajectory from zarr datastore.

        Args:
            zarr_file_path: The zarr datastore file path.
            trajectory_action_path: The pathon within the zarr datastore to the trajectory action data.
            trajectory_state_path: The pathon within the zarr datastore to the trajectory state data.
            trajectory_timestamp_path: The pathon within the zarr datastore to the timestamp data.

        Returns:
            A mapping from episode ids to tuples of numpy arrays containing the action and timestamp data.
        """
        ret_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        data_zarr = ReplayBuffer.create_from_path(zarr_file_path)
        episode_ends = data_zarr.episode_ends[:]
        for episode_id in range(len(episode_ends)):
            start_within_episode_id = 0 if episode_id == 0 else episode_ends[episode_id - 1]
            end_within_episode_id = episode_ends[episode_id]
            trajectory_action = np.asarray(data_zarr[trajectory_action_path][start_within_episode_id:end_within_episode_id])
            trajectory_timestamp = np.asarray(
                data_zarr[trajectory_timestamp_path][start_within_episode_id:end_within_episode_id]
            )
            ret_dict[episode_id] = (trajectory_action, trajectory_timestamp)
        return ret_dict

    @staticmethod
    def _create_simulated_episode_ids_to_actions_and_timestamps() -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Create simulated timestamp and trajectory data.

        Returns:
            A mapping from episode ids to tuples of numpy arrays containing the action and timestamp data.
        """
        ret_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        number_of_points = 1000
        open_duration = 120
        timestamps = np.linspace(0, 10, number_of_points).T
        joint_angles_0 = np.linspace(0, 0.2, number_of_points)
        joint_angles_1 = np.concatenate(
            [np.linspace(0, 0.8, int(number_of_points / 2)), np.linspace(0.8, 0, int(number_of_points / 2))]
        )
        joint_angles_2 = np.concatenate(
            [np.linspace(0, -0.8, int(number_of_points / 2)), np.linspace(-0.8, 0, int(number_of_points / 2))]
        )
        joint_angles_3 = np.linspace(0, 0.5, number_of_points)
        joint_angles_4 = np.linspace(0, 0.2, number_of_points)
        joint_angles_5 = np.linspace(0, 0.2, number_of_points) + np.pi / 2.0
        joint_angles_6 = np.linspace(0, 10.2, number_of_points)
        joint_angles_6[int(number_of_points / 2) : int(number_of_points / 2) + open_duration] = 0.0
        joint_angles_6[int(number_of_points / 2) + open_duration : int(number_of_points / 2) + open_duration + 50] = 10.0
        joint_angles_3[int(number_of_points / 2) : int(number_of_points / 2) + open_duration] += 0.2

        joint_angles_a = np.vstack(
            [joint_angles_0, joint_angles_1, joint_angles_2, joint_angles_3, joint_angles_4, joint_angles_5, joint_angles_6]
        ).T
        ret_dict[0] = (joint_angles_a, timestamps)

        joint_angles_b = np.vstack(
            [
                joint_angles_0 - 0.6,
                joint_angles_1,
                joint_angles_2,
                joint_angles_3,
                joint_angles_4,
                joint_angles_5,
                joint_angles_6,
            ]
        ).T
        ret_dict[1] = (joint_angles_b, timestamps)

        return ret_dict

    @staticmethod
    def _find_nearest(array: np.ndarray, value: float) -> int:
        index = int(np.searchsorted(array, value, side="left"))
        if index > 0 and (index == len(array) or abs(value - array[index - 1]) < abs(value - array[index])):
            index -= 1
        return index

    def _get_current_action(self, action_data: np.ndarray, timestamps: np.ndarray, current_timestamp: float) -> np.ndarray:
        index = self._find_nearest(timestamps, current_timestamp)
        return action_data[index].copy()

    def forward(self, observations: dict[str, torch.tensor]) -> torch.tensor:
        """Returns the action to take given the current observations.

        Args:
            observations (dict[str, torch.tensor]): A dictionary containing the current observations.

        Returns:
            torch.tensor: The action to take, typically a tensor representing the action space.
        """
        joint_angle_data, timestamps = self._data
        current_timestamp = observations["timestamp"].item()
        action = self._get_current_action(joint_angle_data, timestamps, current_timestamp)
        action[-2] -= np.pi / 2.0
        action[-1] = 0.05 if action[-1] < 0.01 else 0.0

        if current_timestamp > timestamps[-1]:
            print("Just finished episode", self._episode_id)
            self._episode_id += 1
            print("Starting episode", self._episode_id)
            self._data = self._action_data[self._episode_id]
            return torch.tensor([], device=self._device, dtype=torch.float32)

        return torch.tensor(action, device=self._device, dtype=torch.float32)

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        # No state to reset in this random policy
        # self._episode_id = 0
