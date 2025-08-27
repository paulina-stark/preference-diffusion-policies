"""ReplayPolicy class for executing actions based on pre-recorded trajectories from a zarr datastore."""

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
            zarr_file_path: The path to the zarr datastore file containing the recorded trajectories.
            normalize_timestamps: If True, normalizes timestamps to start from zero.
            timestamp_speedup_factor: Factor by which to speed up the timestamps.
        """
        super().__init__()
        action_data_raw = self._load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
            zarr_file_path=zarr_file_path,
        )

        self._action_data: dict[int, tuple[np.ndarray, np.ndarray, bool]] = self._dont_double_open_hook(action_data_raw)
        self._action_data = self._move_eef_down_slightly_when_closing_hook(self._action_data)

        self._action_data = {
            id: (data[0], data[1] / timestamp_speedup_factor, data[2]) for id, data in self._action_data.items()
        }
        if normalize_timestamps:
            self._action_data = {id: (data[0], data[1] - data[1][0], data[2]) for id, data in self._action_data.items()}

        self._episode_id = 0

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
            trajectory_action = np.asarray(
                data_zarr[trajectory_action_path][start_within_episode_id:end_within_episode_id]
            )
            trajectory_timestamp = np.asarray(
                data_zarr[trajectory_timestamp_path][start_within_episode_id:end_within_episode_id]
            )
            ret_dict[episode_id] = (trajectory_action, trajectory_timestamp)
        return ret_dict

    @staticmethod
    def _find_nearest(array: np.ndarray, value: float) -> int:
        index = int(np.searchsorted(array, value, side="left"))
        if index > 0 and (index == len(array) or abs(value - array[index - 1]) < abs(value - array[index])):
            index -= 1
        return index

    def _get_current_action(
        self, action_data: np.ndarray, timestamps: np.ndarray, current_timestamp: float
    ) -> np.ndarray:
        index = self._find_nearest(timestamps, current_timestamp)
        return action_data[index].copy()

    def forward(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        joint_angle_data, timestamps, episode_contains_gripping_motion = self._action_data[self._episode_id]
        current_timestamp = observations["timestamp"].item()

        if current_timestamp > timestamps[-1] or not episode_contains_gripping_motion:
            print("Just finished episode", self._episode_id)
            self._episode_id += 1
            print("Starting episode", self._episode_id)
            if self._episode_id not in self._action_data:
                return None
            return np.array([], dtype=np.float32)

        action = self._get_current_action(joint_angle_data, timestamps, current_timestamp)
        action[-2] -= np.pi / 2.0
        action[-1] = 0.05 if action[-1] < 0.01 else 0.0

        return action.astype(np.float32)

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        # No state to reset in this random policy
        # self._episode_id = 0

    def _dont_double_open_hook(
        self,
        arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray]],
    ) -> dict[int, tuple[np.ndarray, np.ndarray, bool]]:
        """Don't open the hook again once it has gripped.

        Args:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.

        Returns:
            A mapping from episode ids to the Z1 trajectory data recording, but altered in the above stated way.
        """
        ret_dict: dict[int, tuple[np.ndarray, np.ndarray, bool]] = {}
        for k, v in arm_movement_data.items():
            angles, timestamps = v
            diff_arr = np.diff(angles[:, -1])
            change_indices = np.where(diff_arr != 0)[0] + 1
            episode_contains_gripping_motion = change_indices.size != 0
            if episode_contains_gripping_motion:
                angles[change_indices[0] : change_indices[-1], -1] = angles[:, -1].max()
            else:
                print(
                    f"WARNING: for episode {k}, the hook was neither opened nor closed! This episode should be skipped in processing."
                )
            ret_dict[k] = angles, timestamps, episode_contains_gripping_motion
        return ret_dict

    def _move_eef_down_slightly_when_closing_hook(
        self,
        arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray, bool]],
    ) -> dict[int, tuple[np.ndarray, np.ndarray, bool]]:
        """Move the arm down slightly when closing the gripper and up when opening it.

        Args:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.

        Returns:
            A mapping from episode ids to the Z1 trajectory data recording, but altered in the above stated way.
        """
        joint_id_to_move = 3
        angle_to_move_by_rad = np.radians(20)
        step_blur_kernel_size = 2

        ret_dict = {}
        for k, v in arm_movement_data.items():
            angles, timestamps, episode_contains_gripping_motion = v
            mask = angles[:, -1] != 0
            angle_adaptation = np.zeros_like(angles[:, joint_id_to_move])
            angle_adaptation[mask] += angle_to_move_by_rad
            kernel = np.ones(step_blur_kernel_size) / step_blur_kernel_size
            angle_adaptation_blurred = np.convolve(angle_adaptation, kernel, mode="same")
            angles[:, joint_id_to_move] += angle_adaptation_blurred
            ret_dict[k] = angles, timestamps, episode_contains_gripping_motion
        return ret_dict
