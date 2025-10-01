"""A module that provides a MuJoCo environment for replaying recorded trajectories."""

import mujoco
import numcodecs
import numpy as np
from imagecodecs.numcodecs import Jpegxl
from scipy.spatial.transform import Rotation

from external.diffusion_policy.diffusion_policy.common.replay_buffer import ReplayBuffer

from ..geometry.pose3 import Pose3
from .z1_base_env import Z1BaseEnv

numcodecs.register_codec(Jpegxl)


class Z1ReplayEnv(Z1BaseEnv):
    """A class that provides a MuJoCo environment for replaying recorded trajectories."""

    def __init__(self, zarr_file_path: str, nstep: int = 1, render_mode: str | None = None, timestamp_speedup_factor: float = 1.0, normalize_timestamps: bool = True):
        """Initialize the replay environment with a trajectory file.

        Args:
            zarr_file_path: The path to the zarr file containing the recorded trajectories.
            nstep: The number of simulation steps to take per call to step().
            render_mode: The render mode to use for the environment.
            timestamp_speedup_factor: A factor to speed up (>1) or slow down (<1) the playback of the recorded trajectories.
            normalize_timestamps: If True, the timestamps are normalized to start at 0 for each episode.
        """
        super().__init__(nstep=nstep, render_mode=render_mode)

        raw_action_data = self._load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
            zarr_file_path=zarr_file_path,
        )

        self._episode_id_to_target_poses_for_peduncle = self._calculate_target_poses_for_branches(
            raw_action_data, "gripper_stator_box2"
        )

        self._action_data: dict[int, tuple[np.ndarray, np.ndarray, bool]] = self._dont_double_open_hook(raw_action_data)
        self._action_data = self._move_eef_down_slightly_when_closing_hook(self._action_data)

        self._action_data = {
            id: (data[0], data[1] / timestamp_speedup_factor, data[2]) for id, data in self._action_data.items()
        }
        if normalize_timestamps:
            self._action_data = {id: (data[0], data[1] - data[1][0], data[2]) for id, data in self._action_data.items()}

        self._letting_go_counter = 0

        self._harvesting_success_episode_ids = []

        self._num_episodes = max(raw_action_data.keys())
        print("Loaded replay data for", self._num_episodes + 1, "episodes.")

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation.

        Args:
            seed: The seed for the RNG.
            options: A dictionary with options.

        Returns:
            A tuple of initial observations and an info dictionary.
        """
        self._letting_go_counter = 0
        branch_geom_id = self.model.geom(self._branch_geom_names[0]).id
        self.model.geom_conaffinity[branch_geom_id] = 3
        obs, info = super().reset(seed=seed, options=options)

        # If it is an episode without a gripping pose, do not attach any branches and just return (as this should be skipped anyhow).
        if self._episode_id not in self._episode_id_to_target_poses_for_peduncle:
            return obs, info
        z1_base_tform_gripping_pose_numpy = self._episode_id_to_target_poses_for_peduncle[self._episode_id]

        # Normalize the quaternion. MuJoCo returns quaternions in scalar first layout.
        z1_base_tform_gripping_pose_rotation = Rotation.from_quat(
            z1_base_tform_gripping_pose_numpy[3:7], scalar_first=True
        ).as_quat(scalar_first=False)
        z1_base_tform_gripping_pose = Pose3(
            x=z1_base_tform_gripping_pose_numpy[0],
            y=z1_base_tform_gripping_pose_numpy[1],
            z=z1_base_tform_gripping_pose_numpy[2],
            rx=z1_base_tform_gripping_pose_rotation[0],
            ry=z1_base_tform_gripping_pose_rotation[1],
            rz=z1_base_tform_gripping_pose_rotation[2],
            w=z1_base_tform_gripping_pose_rotation[3],
        )
        self._set_pillar_and_branches_target_poses(z1_base_tform_gripping_pose)
        reset_action = self._action_data[self._episode_id][0][0].copy()
        reset_action[-2] -= np.pi / 2.0
        reset_action[-1] = 0.05 if reset_action[-1] < 0.01 else 0.0
        self.data.ctrl[:] = reset_action
        self._run_simulation_for_some_time()
        obs = self._get_obs()
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Take a step in the environment using the provided action.

        Args:
            action: The control action to use for this simulation step.

        Returns:
            A tuple with the observations dict, a reward value, flags for if the simulation is terminated or truncated, and an info dict.
        """
        # Determine if the peduncle is still connected to the pillar.
        peduncle_still_welded_on = False
        detachable_branch_geom_name = list(self._branch_geoms.keys())[0]
        detachable_branch_geom_id = self.model.body(detachable_branch_geom_name).id
        weld_id = self._welds[detachable_branch_geom_name]
        if not (weld_id == -1 or detachable_branch_geom_id == -1):
            peduncle_still_welded_on = self.data.eq_active[weld_id] == 1

        # Determine the gripper state.
        gripper_open = (
            self.data.qpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self._gripper_joint_name)] > 0.03
        )

        # The friction should be high if the gripper is closed and the peduncle is not attached anymore in order to clamp the peduncle firmly.
        new_sliding_friction = 0.001
        new_torsional_friction = 0.001
        new_rolling_friction = 0.001
        if not gripper_open and not peduncle_still_welded_on:
            new_sliding_friction = 10
            new_torsional_friction = 10
            new_rolling_friction = 10
        self.model.geom_friction[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self._branch_geom_names[0])
        ] = [new_sliding_friction, new_torsional_friction, new_rolling_friction]
        self.model.geom_friction[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self._branch_geom_names[-1])
        ] = [new_sliding_friction, new_torsional_friction, new_rolling_friction]

        # Disable contacts between the hook and the branch when putting the branch in the box.
        if gripper_open and not peduncle_still_welded_on:
            self._letting_go_counter += 1
            if self._letting_go_counter > 3:
                branch_geom_id = self.model.geom(self._branch_geom_names[0]).id
                self.model.geom_conaffinity[branch_geom_id] = 1

        # Check if the branch is touching the box bottom plate (which means, that it was a successful harvesting motion).
        branch_is_placed_in_box = False
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            contact_names = set([self.model.geom(contact.geom1).name, self.model.geom(contact.geom2).name])
            if self._box_bottom_plate_geom_name in contact_names and self._branch_geom_names[0] in contact_names:
                branch_is_placed_in_box = True
        if branch_is_placed_in_box:
            if not self._episode_id in self._harvesting_success_episode_ids:
                self._harvesting_success_episode_ids.append(self._episode_id)
                print("Successfully harvested in episodes:", self._harvesting_success_episode_ids)
                not_successful = sorted(
                    list(
                        set(list(range(max(self._harvesting_success_episode_ids))))
                        - set(self._harvesting_success_episode_ids)
                    )
                )
                print("Not successfully harvested in episodes:", not_successful)

        obs, reward, terminated, truncated, info = super().step(action)
        if "next_action" not in obs:
            terminated = True
        return obs, reward, terminated, truncated, info

    def close(self):
        """Close the simulation and clean up the environment.

        Calling close on an already closed environment has no effect and won't raise an error.
        """
        super().close()

    @staticmethod
    def _find_nearest(array: np.ndarray, value: float) -> int:
        index = int(np.searchsorted(array, value, side="left"))
        if index > 0 and (index == len(array) or abs(value - array[index - 1]) < abs(value - array[index])):
            index -= 1
        return index

    @staticmethod
    def _get_current_action(
        action_data: np.ndarray, timestamps: np.ndarray, current_timestamp: float
    ) -> np.ndarray:
        index = Z1ReplayEnv._find_nearest(timestamps, current_timestamp)
        return action_data[index].copy()

    def _get_obs(self):
        """Get the current observation from the environment."""
        obs = super()._get_obs()
        current_timestamp = self.data.time

        joint_angle_data, timestamps, episode_contains_gripping_motion = self._action_data[self._episode_id]

        if current_timestamp > timestamps[-1] or not episode_contains_gripping_motion:
            print("Just finished episode", self._episode_id)
            return obs

        action = self._get_current_action(joint_angle_data, timestamps, current_timestamp)
        action[-2] -= np.pi / 2.0
        action[-1] = 0.05 if action[-1] < 0.01 else 0.0
        obs["next_action"] = action

        return obs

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

    def _get_goal_states_in_robot_base_frame(
        self, arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray]], eef_geom_id: int
    ) -> dict[int, np.ndarray]:
        """Return goal states in the robot's base frame for each episode in the replay buffer.

        The goal state is defined as the state where the last grasp action in the episode is taken.

        Arguments:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.
            eef_geom_id: The hook thumper geom's id in the scene XML file.

        Returns:
            A dictionary mapping episode ids to the end-effector poses in the robot base's frame.
            The pose is given as a 7-dimensional numpy array in the format [x, y, z, w, rx, ry, rz].
        """
        kOpenThreshold: float = 1.25
        kHysteresis: float = 0.05

        return_dict: dict[int, np.ndarray] = {}

        original_qpos = self.data.qpos[:7]

        def forwards_kinematic(joint_angles: np.ndarray, eef_geom_id: int):
            self.data.qpos[:7] = joint_angles
            mujoco.mj_forward(self.model, self.data)
            end_effector_pos = self.data.geom_xpos[eef_geom_id]
            end_effector_mat = self.data.geom_xmat[eef_geom_id].reshape(3, 3)
            end_effector_rot = Rotation.from_matrix(end_effector_mat).as_quat(scalar_first=True)
            return np.hstack([end_effector_pos, end_effector_rot])

        for episode_id, data in arm_movement_data.items():
            joint_angle_data, timestamps = data[0], data[1]
            is_open: bool = False
            for joint_angles in joint_angle_data:
                if not is_open:
                    if joint_angles[-1] < kOpenThreshold:
                        is_open = True
                else:
                    if joint_angles[-1] > kOpenThreshold + kHysteresis:
                        is_open = False
                        if joint_angles[1] > 0.6:
                            robot_base_tform_eef = forwards_kinematic(joint_angles, eef_geom_id)
                            return_dict[episode_id] = robot_base_tform_eef
                            continue

        self.data.qpos[:7] = original_qpos

        return return_dict

    def _calculate_target_poses_for_branches(
        self, arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray]], hook_geom_name: str
    ) -> dict[int, np.ndarray]:
        """Return the pose the target peduncle should be in such that it is grasped by the gripper.

        Args:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.
            hook_geom_name: The hook thumper geom's name in the scene XML file.

        Returns:
            A mapping from episode id to peduncle geom target pose as a 7-dimensional numpy array ([x, y, z, w, rx, ry, rz]).
        """
        # Get the MuJoCo IDs of the relevant geoms.
        hook_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, hook_geom_name)

        # Calculate where the hook was closed.
        episode_to_goal_states_in_robot_base_frame = self._get_goal_states_in_robot_base_frame(
            arm_movement_data, hook_geom_id
        )

        return episode_to_goal_states_in_robot_base_frame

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
